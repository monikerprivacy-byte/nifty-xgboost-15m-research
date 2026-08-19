from __future__ import annotations

from html import escape
from typing import Iterable

import streamlit as st

FEMALE_TRADER_IMAGE = "https://images.unsplash.com/photo-1573497019940-1c28c88b4f3e?auto=format&fit=crop&w=1800&q=80"
MALE_TRADER_IMAGE = "https://images.unsplash.com/photo-1507679799987-c73779587ccf?auto=format&fit=crop&w=1200&q=80"


def apply_sci_fi_bloomberg_theme() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700;800&family=JetBrains+Mono:wght@500;700&family=Sora:wght@400;500;600;700&display=swap');

:root {
  --bb-bg-0: #07101e;
  --bb-bg-1: #0b1428;
  --bb-panel: rgba(9, 18, 35, 0.74);
  --bb-panel-strong: rgba(7, 14, 28, 0.84);
  --bb-card: rgba(255, 255, 255, 0.05);
  --bb-card-alt: rgba(255, 255, 255, 0.035);
  --bb-line: rgba(163, 188, 255, 0.12);
  --bb-line-strong: rgba(0, 234, 255, 0.28);
  --bb-cyan: #00eaff;
  --bb-aqua: #00ffc8;
  --bb-purple: #b56dff;
  --bb-text: #f1f7ff;
  --bb-muted: #96a7c7;
  --bb-mono: 'JetBrains Mono', monospace;
  --bb-ui: 'Sora', sans-serif;
  --bb-display: 'Inter', sans-serif;
  --bb-shadow: 0 24px 80px rgba(0, 0, 0, 0.34);
}

html,
body,
[class*="css"],
[data-testid="stAppViewContainer"],
[data-testid="stSidebar"] {
  font-family: var(--bb-ui);
  color: var(--bb-text);
}

[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(circle at 12% 14%, rgba(0, 234, 255, 0.16), transparent 30%),
    radial-gradient(circle at 84% 10%, rgba(181, 109, 255, 0.16), transparent 28%),
    radial-gradient(circle at 50% 100%, rgba(0, 255, 200, 0.10), transparent 40%),
    linear-gradient(145deg, var(--bb-bg-0) 0%, var(--bb-bg-1) 100%);
}

[data-testid="stAppViewContainer"]::before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  background-image:
    linear-gradient(rgba(255, 255, 255, 0.022) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255, 255, 255, 0.022) 1px, transparent 1px);
  background-size: 70px 70px;
  opacity: 0.7;
  z-index: 0;
}

[data-testid="stAppViewContainer"]::after {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  background:
    radial-gradient(circle at 30% 30%, rgba(0, 234, 255, 0.05), transparent 24%),
    radial-gradient(circle at 70% 36%, rgba(181, 109, 255, 0.05), transparent 26%);
  animation: pageGlow 14s ease-in-out infinite;
}

[data-testid="stHeader"] {
  background: transparent;
}

[data-testid="stSidebar"] {
  background:
    linear-gradient(180deg, rgba(8, 16, 31, 0.94), rgba(8, 16, 31, 0.88));
  border-right: 1px solid rgba(0, 234, 255, 0.12);
}

[data-testid="stSidebar"]::before {
  content: "";
  position: absolute;
  inset: 0;
  pointer-events: none;
  background:
    radial-gradient(circle at 20% 10%, rgba(0, 234, 255, 0.10), transparent 26%),
    radial-gradient(circle at 80% 0%, rgba(181, 109, 255, 0.10), transparent 20%);
}

section[data-testid="stSidebar"] .block-container,
[data-testid="stSidebarUserContent"] {
  position: relative;
  z-index: 1;
}

.block-container {
  max-width: 1440px;
  padding-top: 1.15rem;
  padding-bottom: 2.5rem;
  position: relative;
  z-index: 1;
}

h1,
h2,
h3,
h4,
h5,
h6 {
  font-family: var(--bb-display);
  color: var(--bb-text);
  letter-spacing: -0.02em;
}

p,
label,
li,
.stMarkdown,
.stCaption,
.stText,
.stMetric {
  color: var(--bb-text);
}

code,
pre,
.mono,
.metric-number,
.terminal-line,
.terminal-time,
.terminal-confidence,
.neo-metric__value,
.bias-indicator__numbers,
.data-grid__cell--mono {
  font-family: var(--bb-mono);
}

.stCaption {
  color: var(--bb-muted);
}

.stButton > button,
.stDownloadButton > button,
[data-testid="baseButton-secondary"],
[data-testid="baseButton-primary"] {
  border-radius: 16px;
  border: 1px solid rgba(0, 234, 255, 0.28);
  background: linear-gradient(135deg, rgba(0, 234, 255, 0.16), rgba(181, 109, 255, 0.18));
  color: var(--bb-text);
  font-weight: 600;
  padding: 0.75rem 1rem;
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.22);
  transition: transform 0.18s ease, border-color 0.18s ease, background 0.18s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="baseButton-secondary"]:hover,
[data-testid="baseButton-primary"]:hover {
  transform: translateY(-2px);
  border-color: rgba(0, 255, 200, 0.45);
}

[data-baseweb="input"],
[data-baseweb="select"],
.stTextInput > div > div,
.stNumberInput > div > div,
.stTextArea textarea {
  background: rgba(255, 255, 255, 0.04) !important;
  border: 1px solid rgba(255, 255, 255, 0.08) !important;
  border-radius: 16px !important;
  color: var(--bb-text) !important;
  box-shadow: none !important;
}

[data-baseweb="slider"] [role="slider"] {
  background: linear-gradient(90deg, var(--bb-cyan), var(--bb-purple)) !important;
  border-color: rgba(255, 255, 255, 0.4) !important;
}

[data-baseweb="slider"] > div > div > div {
  background: rgba(255, 255, 255, 0.12) !important;
}

[data-baseweb="tag"],
.stMultiSelect [data-baseweb="tag"] {
  background: rgba(0, 234, 255, 0.16) !important;
  border: 1px solid rgba(0, 234, 255, 0.22) !important;
}

.page-banner {
  position: relative;
  overflow: hidden;
  min-height: 420px;
  border-radius: 28px;
  border: 1px solid rgba(255, 255, 255, 0.08);
  background:
    linear-gradient(110deg, rgba(4, 10, 22, 0.86), rgba(7, 14, 29, 0.42)),
    var(--banner-image) center/cover no-repeat;
  box-shadow: var(--bb-shadow);
  margin-bottom: 1.1rem;
}

.page-banner__overlay {
  position: absolute;
  inset: 0;
  background:
    radial-gradient(circle at 16% 18%, rgba(0, 234, 255, 0.12), transparent 26%),
    radial-gradient(circle at 86% 12%, rgba(181, 109, 255, 0.12), transparent 22%),
    linear-gradient(90deg, rgba(3, 8, 18, 0.84) 0%, rgba(3, 8, 18, 0.62) 44%, rgba(3, 8, 18, 0.18) 100%);
}

.page-banner__content {
  position: relative;
  z-index: 1;
  padding: 2.4rem 2.4rem 2rem;
  max-width: 760px;
}

.page-banner__kicker,
.section-heading__kicker,
.neo-card__eyebrow,
.terminal-feed__eyebrow,
.human-trader-card__kicker {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.45rem 0.72rem;
  border-radius: 999px;
  border: 1px solid rgba(0, 234, 255, 0.20);
  background: rgba(255, 255, 255, 0.04);
  color: var(--bb-cyan);
  font-size: 0.75rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}

.page-banner__content h1 {
  margin: 1rem 0 0.75rem;
  font-size: clamp(2.3rem, 4.8vw, 4.5rem);
  line-height: 0.98;
}

.page-banner__content p {
  max-width: 620px;
  margin: 0;
  color: #d5e1f7;
  font-size: 1rem;
  line-height: 1.7;
}

.page-banner__chips,
.neo-card__footer,
.capsule-row,
.quick-link-card__chips {
  display: flex;
  flex-wrap: wrap;
  gap: 0.65rem;
  margin-top: 1.05rem;
}

.page-banner__aside,
.human-trader-card {
  position: absolute;
  right: 1.6rem;
  top: 1.4rem;
  width: min(290px, 31vw);
  background: rgba(5, 12, 25, 0.58);
  border: 1px solid rgba(0, 234, 255, 0.24);
  border-radius: 24px;
  backdrop-filter: blur(12px);
  overflow: hidden;
  box-shadow: 0 18px 50px rgba(0, 0, 0, 0.28);
  z-index: 1;
}

.page-banner__aside img,
.human-trader-card img {
  width: 100%;
  height: 240px;
  object-fit: cover;
  display: block;
}

.page-banner__aside-body,
.human-trader-card__body {
  padding: 1rem 1rem 1.05rem;
}

.page-banner__aside-label,
.human-trader-card__title {
  color: var(--bb-text);
  font-family: var(--bb-display);
  font-size: 1rem;
  font-weight: 700;
}

.page-banner__aside-caption,
.human-trader-card__caption,
.neo-card__subtitle,
.quick-link-card__copy,
.data-grid__muted {
  margin-top: 0.45rem;
  color: var(--bb-muted);
  line-height: 1.55;
  font-size: 0.92rem;
}

.holo-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.5rem 0.82rem;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.05);
  border: 1px solid rgba(0, 234, 255, 0.18);
  color: #dffcff;
  font-size: 0.8rem;
  font-weight: 600;
  letter-spacing: 0.04em;
}

.holo-chip--purple {
  border-color: rgba(181, 109, 255, 0.28);
  color: #f0dbff;
}

.holo-chip--aqua {
  border-color: rgba(0, 255, 200, 0.24);
  color: #d7fff6;
}

.glow-divider {
  width: 100%;
  height: 1px;
  margin: 1.2rem 0 1.4rem;
  background: linear-gradient(90deg, transparent, rgba(0, 234, 255, 0.55), rgba(181, 109, 255, 0.55), transparent);
  box-shadow: 0 0 24px rgba(0, 234, 255, 0.18);
}

.section-heading {
  margin: 0 0 1rem;
}

.section-heading h2,
.section-heading h3 {
  margin: 0.7rem 0 0.4rem;
}

.section-heading p {
  margin: 0;
  color: var(--bb-muted);
}

.neo-metric {
  position: relative;
  overflow: hidden;
  min-height: 160px;
  padding: 1.15rem 1.2rem;
  border-radius: 22px;
  background: var(--bb-card);
  backdrop-filter: blur(14px);
  border: 1px solid rgba(255, 255, 255, 0.08);
  box-shadow: var(--bb-shadow);
  transition: transform 0.18s ease;
}

.neo-metric:hover {
  transform: translateY(-2px);
}

.neo-metric::before {
  content: "";
  position: absolute;
  inset: 0 auto 0 0;
  width: 4px;
  background: linear-gradient(180deg, var(--bb-cyan), var(--bb-aqua));
}

.neo-metric.negative::before {
  background: linear-gradient(180deg, var(--bb-purple), #ff8ff0);
}

.neo-metric.neutral::before {
  background: linear-gradient(180deg, rgba(255,255,255,0.65), rgba(255,255,255,0.2));
}

.neo-metric__label {
  color: var(--bb-muted);
  font-size: 0.82rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}

.neo-metric__value {
  margin-top: 0.85rem;
  font-size: clamp(1.4rem, 2vw, 2.05rem);
  font-weight: 700;
}

.neo-metric__delta,
.neo-metric__foot {
  margin-top: 0.65rem;
  color: #d9ebff;
  font-size: 0.92rem;
}

.metric-row {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 1rem;
}

.neo-card,
.glass-panel,
.quick-link-card {
  position: relative;
  overflow: hidden;
  padding: 1.2rem 1.2rem 1.15rem;
  border-radius: 24px;
  background: var(--bb-card-alt);
  border: 1px solid rgba(255, 255, 255, 0.08);
  box-shadow: var(--bb-shadow);
  backdrop-filter: blur(13px);
}

.neo-card::before,
.glass-panel::before,
.quick-link-card::before {
  content: "";
  position: absolute;
  inset: 0;
  pointer-events: none;
  background: linear-gradient(135deg, rgba(0, 234, 255, 0.06), transparent 35%, rgba(181, 109, 255, 0.06));
}

.neo-card__title,
.quick-link-card__title {
  margin: 0.75rem 0 0.2rem;
  font-family: var(--bb-display);
  font-size: 1.3rem;
}

.quick-link-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 1rem;
}

.quick-link-card {
  min-height: 210px;
}

.quick-link-card__index {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 36px;
  height: 36px;
  border-radius: 12px;
  border: 1px solid rgba(0, 234, 255, 0.22);
  background: rgba(0, 234, 255, 0.10);
  color: var(--bb-cyan);
  font-family: var(--bb-mono);
  font-size: 0.86rem;
}

.status-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.48rem 0.75rem;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.08);
  background: rgba(255, 255, 255, 0.04);
  font-size: 0.82rem;
  color: var(--bb-text);
}

.status-badge::before {
  content: "";
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.5);
}

.status-badge--online::before,
.status-badge--good::before {
  background: var(--bb-aqua);
}

.status-badge--warn::before {
  background: #ffd76a;
}

.status-badge--danger::before,
.status-badge--offline::before {
  background: #ff6ca9;
}

.status-badge--info::before {
  background: var(--bb-cyan);
}

.terminal-feed {
  position: relative;
  overflow: hidden;
  border-radius: 28px;
  background: linear-gradient(180deg, rgba(3, 8, 18, 0.88), rgba(10, 18, 34, 0.78));
  border: 1px solid rgba(255, 255, 255, 0.08);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03), var(--bb-shadow);
  padding: 1.15rem 1.2rem 1.1rem 1.45rem;
}

.neon-strip {
  position: absolute;
  inset: 0 auto 0 0;
  width: 4px;
  background: linear-gradient(180deg, rgba(0, 234, 255, 0.96), rgba(0, 255, 200, 0.7));
  box-shadow: 0 0 16px rgba(0, 234, 255, 0.42);
  animation: stripPulse 4s ease-in-out infinite;
}

.terminal-feed__header,
.neo-card__header,
.data-grid__header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1rem;
  position: relative;
  z-index: 1;
}

.terminal-feed__header h3,
.neo-card__header h3,
.data-grid__header h3 {
  margin: 0.7rem 0 0;
  font-size: 1.45rem;
}

.terminal-feed__status {
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem;
}

.terminal-viewport {
  margin-top: 1rem;
  height: 320px;
  overflow: hidden;
  position: relative;
}

.terminal-track {
  display: flex;
  flex-direction: column;
  gap: 0;
  animation: terminalScroll 24s linear infinite;
  will-change: transform;
}

.terminal-block {
  display: flex;
  flex-direction: column;
}

.terminal-line {
  display: grid;
  grid-template-columns: 104px minmax(0, 1fr) 70px 110px;
  gap: 0.8rem;
  align-items: center;
  padding: 0.68rem 0;
  border-bottom: 1px solid rgba(255, 255, 255, 0.05);
  color: #d7f4ff;
  animation: terminalPulse 8s ease-in-out infinite;
}

.terminal-line:last-child {
  border-bottom: 0;
}

.terminal-line.ce {
  color: #95f6ff;
}

.terminal-line.pe {
  color: #efb2ff;
}

.terminal-time {
  color: #7c90b5;
}

.terminal-symbol {
  font-weight: 700;
  letter-spacing: 0.08em;
}

.terminal-side,
.terminal-confidence {
  justify-self: end;
}

.log-shell {
  display: flex;
  flex-direction: column;
  gap: 0.6rem;
  margin-top: 0.8rem;
}

.log-line {
  display: grid;
  grid-template-columns: 92px minmax(0, 1fr);
  gap: 0.8rem;
  padding: 0.72rem 0.8rem;
  border-radius: 16px;
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid rgba(255, 255, 255, 0.05);
}

.log-line__time {
  color: var(--bb-cyan);
  font-family: var(--bb-mono);
}

.log-line__text {
  color: #dcebff;
}

.data-grid {
  margin-top: 0.95rem;
  border-radius: 20px;
  overflow: hidden;
  border: 1px solid rgba(255, 255, 255, 0.06);
  background: rgba(255, 255, 255, 0.025);
}

.data-grid__row {
  display: grid;
  gap: 0.8rem;
  padding: 0.82rem 1rem;
  border-bottom: 1px solid rgba(255, 255, 255, 0.04);
}

.data-grid__row:last-child {
  border-bottom: 0;
}

.data-grid__row--head {
  background: rgba(255, 255, 255, 0.04);
}

.data-grid__cell {
  color: #dbebff;
  font-size: 0.92rem;
}

.data-grid__cell--head {
  color: var(--bb-cyan);
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 0.76rem;
  font-weight: 600;
}

.progress-shell {
  margin-top: 0.55rem;
  height: 12px;
  border-radius: 999px;
  overflow: hidden;
  background: rgba(255, 255, 255, 0.08);
}

.progress-bar {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--bb-cyan), var(--bb-aqua));
}

.progress-bar.purple {
  background: linear-gradient(90deg, var(--bb-purple), #ff93f5);
}

.progress-bar.gold {
  background: linear-gradient(90deg, #ffcf66, #ff9d5b);
}

.trend-stack,
.bar-stack {
  display: flex;
  flex-direction: column;
  gap: 0.95rem;
  margin-top: 0.9rem;
}

.trend-bar__label,
.bar-row__label {
  display: flex;
  justify-content: space-between;
  gap: 1rem;
  color: #dce9ff;
  font-size: 0.92rem;
}

.trend-bar__track,
.bar-row__track {
  margin-top: 0.4rem;
  height: 10px;
  border-radius: 999px;
  overflow: hidden;
  background: rgba(255, 255, 255, 0.08);
}

.trend-bar__fill,
.bar-row__fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--bb-cyan), var(--bb-aqua));
}

.trend-bar__fill.purple,
.bar-row__fill.purple {
  background: linear-gradient(90deg, var(--bb-purple), #ff95f4);
}

.trend-bar__fill.gold,
.bar-row__fill.gold {
  background: linear-gradient(90deg, #ffd266, #ffa64b);
}

.bias-indicator {
  margin-top: 1rem;
  padding: 1rem;
  border-radius: 20px;
  background: rgba(255, 255, 255, 0.035);
  border: 1px solid rgba(255, 255, 255, 0.06);
}

.bias-indicator__title {
  color: var(--bb-muted);
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 0.78rem;
}

.bias-indicator__value {
  margin-top: 0.5rem;
  font-size: 1.25rem;
  font-family: var(--bb-display);
}

.bias-indicator__numbers {
  margin-top: 0.6rem;
  color: #dce9ff;
}

.heat-grid {
  margin-top: 0.95rem;
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.85rem;
}

.heat-cell {
  min-height: 120px;
  padding: 1rem;
  border-radius: 20px;
  border: 1px solid rgba(255, 255, 255, 0.08);
  background: rgba(255, 255, 255, 0.03);
}

.heat-cell__label {
  color: var(--bb-muted);
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}

.heat-cell__value {
  margin-top: 0.65rem;
  font-size: 1.65rem;
  font-family: var(--bb-display);
}

.heat-cell.cyan {
  border-color: rgba(0, 234, 255, 0.22);
  background: linear-gradient(180deg, rgba(0, 234, 255, 0.10), rgba(255, 255, 255, 0.03));
}

.heat-cell.aqua {
  border-color: rgba(0, 255, 200, 0.22);
  background: linear-gradient(180deg, rgba(0, 255, 200, 0.10), rgba(255, 255, 255, 0.03));
}

.heat-cell.purple {
  border-color: rgba(181, 109, 255, 0.22);
  background: linear-gradient(180deg, rgba(181, 109, 255, 0.10), rgba(255, 255, 255, 0.03));
}

.heat-cell.gold {
  border-color: rgba(255, 209, 102, 0.22);
  background: linear-gradient(180deg, rgba(255, 209, 102, 0.11), rgba(255, 255, 255, 0.03));
}

.reveal {
  animation: bbFadeUp 0.48s ease both;
}

@keyframes bbFadeUp {
  from {
    opacity: 0;
    transform: translateY(12px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes terminalScroll {
  from {
    transform: translateY(0);
  }
  to {
    transform: translateY(-50%);
  }
}

@keyframes terminalPulse {
  0%, 100% {
    opacity: 0.985;
    transform: translateY(0);
  }
  50% {
    opacity: 0.995;
    transform: translateY(-1px);
  }
}

@keyframes stripPulse {
  0%, 100% {
    opacity: 0.95;
  }
  50% {
    opacity: 1;
  }
}

@keyframes pageGlow {
  0%, 100% {
    opacity: 0.85;
    transform: translateY(0);
  }
  50% {
    opacity: 1;
    transform: translateY(-4px);
  }
}

@media (max-width: 1180px) {
  .page-banner__aside,
  .human-trader-card {
    position: static;
    width: calc(100% - 2rem);
    margin: 1rem;
  }

  .page-banner__content {
    max-width: 100%;
    padding-right: 1.4rem;
  }

  .quick-link-grid,
  .metric-row,
  .heat-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 820px) {
  .block-container {
    padding-top: 0.8rem;
  }

  .page-banner {
    min-height: 520px;
  }

  .page-banner__content {
    padding: 1.6rem 1.2rem 1rem;
  }

  .page-banner__content h1 {
    font-size: 2.35rem;
  }

  .quick-link-grid,
  .metric-row,
  .heat-grid {
    grid-template-columns: 1fr;
  }

  .terminal-line {
    grid-template-columns: 1fr;
    gap: 0.35rem;
  }

  .terminal-side,
  .terminal-confidence {
    justify-self: start;
  }

  .terminal-feed__header,
  .neo-card__header,
  .data-grid__header {
    flex-direction: column;
  }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def apply_bloomberg_sci_fi_live_terminal_theme() -> None:
    apply_sci_fi_bloomberg_theme()


def apply_premium_theme(
    title: str,
    subtitle: str,
    chips: Iterable[str] | None = None,
    *,
    badge: str = "PREMIUM DESK",
    art_variant: str = "market",
) -> None:
    apply_sci_fi_bloomberg_theme()
    safe_title = escape(title)
    safe_subtitle = escape(subtitle)
    safe_badge = escape(badge)
    chip_html = "".join(f"<span class='holo-chip'>{escape(str(chip))}</span>" for chip in (chips or []))
    st.markdown(
        f"""
        <section class="neo-card reveal">
          <div class="neo-card__header">
            <div>
              <span class="neo-card__eyebrow">{safe_badge}</span>
              <h3 class="neo-card__title">{safe_title}</h3>
              <div class="neo-card__subtitle">{safe_subtitle}</div>
            </div>
          </div>
          <div class="neo-card__footer">{chip_html}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_trading_runbook(title: str, steps: Iterable[str], hint: str = "") -> None:
    items = "".join(f"<li>{escape(str(step))}</li>" for step in steps)
    hint_html = f"<div class='neo-card__subtitle'>{escape(hint)}</div>" if hint else ""
    st.markdown(
        f"""
        <section class="neo-card reveal">
          <div class="neo-card__header">
            <div>
              <span class="neo-card__eyebrow">Runbook</span>
              <h3 class="neo-card__title">{escape(title)}</h3>
            </div>
          </div>
          <ol>{items}</ol>
          {hint_html}
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_trading_cards(title: str, intro: str, cards: Iterable[tuple[str, str, str]]) -> None:
    cards_html = "".join(
        f"""
        <div class="quick-link-card reveal">
          <span class="quick-link-card__index">{escape(label)}</span>
          <h4 class="quick-link-card__title">{escape(name)}</h4>
          <div class="quick-link-card__copy">{escape(text)}</div>
        </div>
        """
        for name, text, label in cards
    )
    st.markdown(
        f"""
        <section class="reveal">
          <div class="section-heading">
            <span class="section-heading__kicker">Layout Guide</span>
            <h3>{escape(title)}</h3>
            <p>{escape(intro)}</p>
          </div>
          <div class="quick-link-grid">{cards_html}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )
