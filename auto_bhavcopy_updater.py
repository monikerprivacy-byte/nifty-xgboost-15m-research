"""
auto_bhavcopy_updater.py - Automatic NSE Bhavcopy Downloader & Processor

Downloads latest Bhavcopy from NSE and processes it automatically.

Usage:
    python3 auto_bhavcopy_updater.py                    # Download today's file
    python3 auto_bhavcopy_updater.py --date 2026-02-14  # Download specific date
    python3 auto_bhavcopy_updater.py --last-n-days 7    # Download last 7 days
"""

import requests
import zipfile
import io
import os
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional
import polars as pl
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from db_manager import DatabaseManager, BhavcopyProcessor
from column_mapper import ColumnMapper


class NSEBhavcopyDownloader:
    """Download and process NSE Bhavcopy files automatically"""

    BASE_URLS = [
        "https://archives.nseindia.com/content/historical/DERIVATIVES",
        "https://nsearchives.nseindia.com/content/historical/DERIVATIVES",
        "https://nsearchives.nseindia.com/content/fo",
    ]
    
    def __init__(self, sanitize_profile: str = "strict"):
        self.db = DatabaseManager()
        self.processor = BhavcopyProcessor(sanitize_profile=sanitize_profile)
        self.mapper = ColumnMapper()
        self.download_dir = PROJECT_ROOT / "downloads" / "bhavcopy"
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.default_headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "keep-alive",
            "Referer": "https://www.nseindia.com/",
        }
        self.last_download_error: str = ""
        self._prime_nse_session()
    
    def _get_bhav_filename(self, date: datetime) -> str:
        """Generate NSE Bhavcopy filename for given date"""
        # Format: fo14FEB2026bhav.csv.zip
        date_str = date.strftime("%d%b%Y").upper()
        return f"fo{date_str}bhav.csv.zip"
    
    def _get_download_url(self, date: datetime) -> str:
        """Generate download URL for given date"""
        year = date.strftime("%Y")
        month = date.strftime("%b").upper()
        filename = self._get_bhav_filename(date)
        return f"{self.BASE_URLS[0]}/{year}/{month}/{filename}"

    def _build_candidate_urls(self, date: datetime) -> list[str]:
        """Build candidate URLs across known NSE archive patterns."""
        year = date.strftime("%Y")
        mon_upper = date.strftime("%b").upper()
        mon_title = date.strftime("%b").title()
        fname_zip = self._get_bhav_filename(date)
        fname_csv = fname_zip.replace(".zip", "")
        # Some mirrors expose numeric-date legacy names.
        fname_num_zip = f"fo{date.strftime('%d%m%Y')}bhav.csv.zip"
        fname_num_csv = fname_num_zip.replace(".zip", "")
        # NSE UDiFF FO format (active from Jul-2024 circular rollout).
        udiff_zip = f"BhavCopy_NSE_FO_0_0_0_{date.strftime('%Y%m%d')}_F_0000.csv.zip"
        udiff_csv = udiff_zip.replace(".zip", "")

        return [
            f"{self.BASE_URLS[0]}/{year}/{mon_upper}/{fname_zip}",
            f"{self.BASE_URLS[0]}/{year}/{mon_title}/{fname_zip}",
            f"{self.BASE_URLS[0]}/{year}/{mon_upper}/{fname_csv}",
            f"{self.BASE_URLS[0]}/{year}/{mon_title}/{fname_csv}",
            f"{self.BASE_URLS[0]}/{year}/{mon_upper}/{fname_num_zip}",
            f"{self.BASE_URLS[0]}/{year}/{mon_title}/{fname_num_zip}",
            f"{self.BASE_URLS[0]}/{year}/{mon_upper}/{fname_num_csv}",
            f"{self.BASE_URLS[0]}/{year}/{mon_title}/{fname_num_csv}",
            f"{self.BASE_URLS[1]}/{year}/{mon_upper}/{fname_zip}",
            f"{self.BASE_URLS[1]}/{year}/{mon_title}/{fname_zip}",
            f"{self.BASE_URLS[1]}/{year}/{mon_upper}/{fname_csv}",
            f"{self.BASE_URLS[1]}/{year}/{mon_title}/{fname_csv}",
            f"{self.BASE_URLS[1]}/{year}/{mon_upper}/{fname_num_zip}",
            f"{self.BASE_URLS[1]}/{year}/{mon_title}/{fname_num_zip}",
            f"{self.BASE_URLS[1]}/{year}/{mon_upper}/{fname_num_csv}",
            f"{self.BASE_URLS[1]}/{year}/{mon_title}/{fname_num_csv}",
            f"{self.BASE_URLS[2]}/{udiff_zip}",
            f"{self.BASE_URLS[2]}/{udiff_csv}",
            f"{self.BASE_URLS[2]}/{fname_zip}",
            f"{self.BASE_URLS[2]}/{fname_csv}",
        ]

    @staticmethod
    def _looks_like_not_published(detail: str) -> bool:
        txt = (detail or "").lower()
        return ("http 404" in txt) and ("timeout" not in txt) and ("403" not in txt)

    @staticmethod
    def _previous_trading_day(ref: datetime) -> datetime:
        """
        Approximate previous trading day by skipping weekends.
        """
        d = ref - timedelta(days=1)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        return d

    def _prime_nse_session(self):
        """
        Warm up NSE session cookies. NSE often serves pseudo-404 without valid cookies.
        """
        warmup_urls = [
            "https://www.nseindia.com/",
            "https://www.nseindia.com/market-data/live-equity-market",
            "https://www.nseindia.com/option-chain",
        ]
        for u in warmup_urls:
            try:
                self.session.get(u, headers=self.default_headers, timeout=10, allow_redirects=True)
                time.sleep(0.2)
            except Exception:
                continue
    
    def download_bhavcopy(self, date: datetime) -> Optional[Path]:
        """
        Download Bhavcopy for specific date
        
        Returns:
            Path to downloaded CSV file or None if failed
        """
        filename = self._get_bhav_filename(date)

        print(f"📥 Downloading: {filename}")
        self.last_download_error = ""

        try:
            headers = dict(self.default_headers)
            headers["Accept-Encoding"] = "gzip, deflate"

            errors = []
            for url in self._build_candidate_urls(date):
                print(f"   URL: {url}")
                try:
                    response = self.session.get(url, headers=headers, timeout=30, allow_redirects=True)
                except Exception as e:
                    errors.append(f"{url} -> {e}")
                    continue

                if response.status_code != 200:
                    errors.append(f"{url} -> HTTP {response.status_code}")
                    continue

                content = response.content
                # ZIP path
                if url.endswith(".zip"):
                    try:
                        with zipfile.ZipFile(io.BytesIO(content)) as z:
                            csv_candidates = [n for n in z.namelist() if n.lower().endswith(".csv")]
                            if not csv_candidates:
                                errors.append(f"{url} -> ZIP has no CSV")
                                continue
                            csv_filename = csv_candidates[0]
                            z.extract(csv_filename, self.download_dir)
                            csv_path = self.download_dir / csv_filename
                            print(f"   ✅ Downloaded: {csv_path}")
                            return csv_path
                    except Exception as e:
                        errors.append(f"{url} -> invalid ZIP ({e})")
                        continue
                else:
                    # Direct CSV path
                    csv_filename = Path(url).name or filename.replace('.zip', '')
                    csv_path = self.download_dir / csv_filename
                    with open(csv_path, "wb") as f:
                        f.write(content)
                    print(f"   ✅ Downloaded CSV: {csv_path}")
                    return csv_path

            print("   ⚠️  File not found on known NSE archive patterns")
            if errors:
                print("   Debug:")
                for e in errors[:4]:
                    print(f"     - {e}")
                self.last_download_error = " | ".join(errors[:4])
            else:
                self.last_download_error = "File not found on known NSE archive patterns"
            return None
                
        except requests.exceptions.Timeout:
            print(f"   ❌ Timeout: NSE server not responding")
            self.last_download_error = "Timeout: NSE server not responding"
            return None
        
        except Exception as e:
            print(f"   ❌ Error: {str(e)}")
            self.last_download_error = str(e)
            return None
    
    def process_and_insert(self, csv_path: Path) -> dict:
        """
        Process downloaded CSV and insert into database
        
        Returns:
            dict with processing statistics
        """
        print(f"\n🔄 Processing: {csv_path.name}")
        
        try:
            # Read CSV
            df_pd = pd.read_csv(csv_path)
            df_pd.columns = [c.strip() for c in df_pd.columns]
            df = pl.from_pandas(df_pd)
            
            print(f"   📊 Loaded: {df.height:,} rows")
            
            # Column mapping
            df = self.mapper.map_columns(df)
            
            if not self.mapper.validate_dataframe(df):
                print(f"   ❌ Validation failed")
                return {"success": False, "error": "Validation failed"}
            
            # Expiry processing with sanitization
            df_processed, sanitization_report = self.processor.process(df)
            
            print(f"   ✅ Sanitized: {df_processed.height:,} rows accepted")
            print(f"      Rejected: {sanitization_report['total_rejected']:,} rows ({sanitization_report['rejection_rate']*100:.1f}%)")
            
            # Insert into database
            total_rows = self.db.insert_data(
                df_processed,
                purge_existing_scope=True,
                scope_df=df,
            )
            
            print(f"   💾 Database now has: {total_rows:,} total rows")
            
            return {
                "success": True,
                "date": csv_path.name,
                "rows_processed": df.height,
                "rows_accepted": df_processed.height,
                "rows_rejected": sanitization_report['total_rejected'],
                "rejection_rate": sanitization_report['rejection_rate'],
                "total_db_rows": total_rows,
            }
            
        except Exception as e:
            print(f"   ❌ Processing error: {str(e)}")
            return {"success": False, "error": str(e)}
    
    def update_today(self, allow_fallback: bool = False) -> dict:
        """
        Download and process today's Bhavcopy.

        By default this is strict: if today's archive is unavailable, it does NOT
        backfill older dates. Set allow_fallback=True to reuse legacy fallback behavior.
        """
        today = datetime.now()
        requested_date = today.date()
        result = self.update_date(today)
        result["date_str"] = today.strftime("%Y-%m-%d")
        if result.get("success"):
            return result

        if allow_fallback:
            # Legacy behavior: pick first successful older trading day.
            bulk = self.update_last_n_days(n_days=1, max_lookback_days=45, strict_window=False)
            ok = [r for r in bulk if r.get("success")]
            if ok:
                picked = ok[0]
                picked["note"] = f"today unavailable; used fallback date {picked.get('date_str')}"
                return picked
        db_max = self._get_db_max_date()
        if self._looks_like_not_published(result.get("detail", "")):
            prev_trading_day = self._previous_trading_day(today).date()
            db_latest = db_max.date() if db_max else None
            db_is_current = bool(db_latest and db_latest >= prev_trading_day)
            return {
                "success": False,
                "no_new_data": True,
                "error": "No new NSE archive file published yet",
                "detail": result.get("detail", ""),
                "requested_date": str(requested_date),
                "previous_trading_date": str(prev_trading_day),
                "db_latest_date": str(db_latest) if db_latest else None,
                "db_is_current": db_is_current,
            }
        return result
    
    def update_date(self, date: datetime) -> dict:
        """Download and process Bhavcopy for specific date"""
        csv_path = self.download_bhavcopy(date)
        
        if csv_path:
            result = self.process_and_insert(csv_path)
            return result
        else:
            return {
                "success": False,
                "error": "Download failed",
                "detail": self.last_download_error or "No detailed download error captured",
            }
    
    def update_last_n_days(
        self,
        n_days: int = 7,
        max_lookback_days: int = 90,
        strict_window: bool = True,
    ) -> list:
        """
        Download and process recent Bhavcopies.

        strict_window=True (default):
          Check only the last N calendar days (today .. today-(N-1)), skipping weekends.
          This prevents accidental processing of older archives when today's file is missing.

        strict_window=False (legacy):
          Download last N successful trading days with deeper lookback fallback.
        """
        results = []
        today = datetime.now()
        successes = 0
        checked = 0

        if strict_window:
            lookback = max(1, int(n_days))
            scan_days = lookback
            print(f"📅 Downloading strict window: last {lookback} calendar day(s) (weekends skipped)...\n")
        else:
            scan_days = max(1, int(max_lookback_days))
            print(
                f"📅 Downloading last {int(n_days)} successful trading days "
                f"(max lookback: {scan_days})...\n"
            )

        for i in range(scan_days):
            if (not strict_window) and successes >= int(n_days):
                break
            date = today - timedelta(days=i)
            checked += 1
            
            # Skip weekends (assuming Saturday=5, Sunday=6)
            if date.weekday() >= 5:
                print(f"⏭️  Skipping {date.strftime('%Y-%m-%d')} (weekend)")
                continue
            
            print(f"\n{'='*70}")
            print(f"Processing: {date.strftime('%Y-%m-%d (%A)')}")
            print(f"{'='*70}")
            
            result = self.update_date(date)
            result['date_str'] = date.strftime('%Y-%m-%d')
            results.append(result)
            if result.get("success"):
                successes += 1
        
        print(f"\n✅ Completed scan: checked={checked}, successes={successes}")
        
        return results

    def _get_db_max_date(self) -> Optional[datetime]:
        """Return latest date available in DB."""
        try:
            stats = self.db.get_statistics()
            _, mx = stats.get("date_range", (None, None))
            if mx is None:
                return None
            return datetime.combine(mx, datetime.min.time())
        except Exception:
            return None

    def update_since_last_db(self, max_days: int = 30) -> list:
        """
        Incremental sync from (db_max_date + 1 day) to today, capped by max_days.
        """
        results = []
        today = datetime.now()
        db_max = self._get_db_max_date()
        start = (db_max + timedelta(days=1)) if db_max else (today - timedelta(days=max_days))
        if (today - start).days > max_days:
            start = today - timedelta(days=max_days)

        print(f"📅 Incremental sync from {start.date()} to {today.date()} (max_days={max_days})")
        d = start
        while d <= today:
            if d.weekday() < 5:
                print(f"\n{'='*70}\nProcessing: {d.strftime('%Y-%m-%d (%A)')}\n{'='*70}")
                r = self.update_date(d)
                r["date_str"] = d.strftime("%Y-%m-%d")
                results.append(r)
            d += timedelta(days=1)

        ok = sum(1 for r in results if r.get("success"))
        if ok == 0:
            print("⚠️ No new archives downloaded in incremental window.")
            if db_max:
                print(f"   DB latest date remains: {db_max.date()}")
        return results


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Auto Bhavcopy Updater - Download and process NSE Bhavcopy files"
    )
    parser.add_argument(
        '--date',
        help='Specific date to download (YYYY-MM-DD)',
        type=str
    )
    parser.add_argument(
        '--last-n-days',
        help='Download last N days',
        type=int
    )
    parser.add_argument(
        '--today',
        help='Download today\'s file',
        action='store_true'
    )
    
    args = parser.parse_args()
    
    updater = NSEBhavcopyDownloader()
    
    print("="*70)
    print("🚀 AUTO BHAVCOPY UPDATER")
    print("="*70)
    
    # Determine what to download
    if args.last_n_days:
        results = updater.update_last_n_days(args.last_n_days)
        
        # Summary
        print("\n" + "="*70)
        print("📊 SUMMARY")
        print("="*70)
        
        successful = sum(1 for r in results if r.get('success'))
        failed = len(results) - successful
        
        print(f"\nTotal attempts: {len(results)}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        
        if successful > 0:
            total_accepted = sum(r.get('rows_accepted', 0) for r in results if r.get('success'))
            print(f"\nTotal rows added to database: {total_accepted:,}")
            
            # Get final database stats
            health = updater.db.get_health_report()
            print(f"Final database rows: {health['total_rows']:,}")
            print(f"Database health: {health['health_score']:.1f}/100")
    
    elif args.date:
        date = datetime.strptime(args.date, '%Y-%m-%d')
        result = updater.update_date(date)
        
        if result['success']:
            print(f"\n✅ Success! Added {result['rows_accepted']:,} rows")
        else:
            print(f"\n❌ Failed: {result.get('error', 'Unknown error')}")
    
    else:
        # Default: today
        print("\nDownloading today's Bhavcopy...")
        result = updater.update_today()
        
        if result['success']:
            print(f"\n✅ Success! Added {result['rows_accepted']:,} rows")
        else:
            print(f"\n❌ Failed: {result.get('error', 'Unknown error')}")
    
    print("\n" + "="*70)
    print("✅ AUTO UPDATER COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
