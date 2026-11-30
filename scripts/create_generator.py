# Script to generate the updated src/dashboard/generator.py for StressSense Phase 4 Stage 3 (Slide 4 Redesign)

from pathlib import Path

generator_path = Path("src/dashboard/generator.py")

html_code = r'''"""HTML Dashboard generator for StressSense Phase 4 Stage 3.

Redesigned for Jury Presentation following Slide 4 ("Intelligent Triage & Interactive Evaluation")
of StressSense_Precision_Drone_Monitoring.pptx.

Compiles all benchmark metrics, representative patch base64 imagery, 4x4 spatial grids,
dynamic re-simulation algorithms, strategy comparisons, and detailed engineering audits
into a single, self-contained, high-performance HTML5 dashboard.
"""

import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.data_builder import DashboardDataBuilder


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>StressSense | Intelligent Drone Crop Monitoring Dashboard</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    :root {
      --bg-canvas: #F8F9F6;
      --bg-card: #FFFFFF;
      --bg-card-subtle: #F1F4F1;
      --border-main: #D1DCD6;
      --border-subtle: #E2E8F0;
      --color-forest: #1B4332;
      --color-forest-dark: #081C15;
      --color-forest-light: #2D6A4F;
      --color-forest-subtle: #E8F0EC;
      --color-blue-primary: #2563EB;
      --color-blue-dark: #1D4ED8;
      --color-blue-light: #3B82F6;
      --color-blue-subtle: #EFF6FF;
      --color-stress-high: #DC2626;
      --color-stress-mod: #D97706;
      --color-stress-healthy: #16A34A;
      --text-title: #081C15;
      --text-body: #2D3748;
      --text-muted: #64748B;
    }

    body {
      background-color: var(--bg-canvas);
      background-image: radial-gradient(#CBD5E1 1.2px, transparent 1.2px);
      background-size: 20px 20px;
      color: var(--text-body);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    .custom-scroll::-webkit-scrollbar {
      width: 6px;
      height: 6px;
    }
    .custom-scroll::-webkit-scrollbar-track {
      background: rgba(0, 0, 0, 0.05);
    }
    .custom-scroll::-webkit-scrollbar-thumb {
      background: #CBD5E1;
      border-radius: 3px;
    }

    .panel-card {
      background: var(--bg-card);
      border: 1px solid var(--border-main);
      border-radius: 10px;
      box-shadow: 0 1px 3px rgba(27, 67, 50, 0.05);
      transition: box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .panel-card:hover {
      box-shadow: 0 4px 12px rgba(27, 67, 50, 0.08);
      border-color: #B7C9C0;
    }

    .grid-cell {
      aspect-ratio: 1 / 1;
      transition: all 0.15s ease-in-out;
      border-radius: 4px;
      user-select: none;
    }
    .grid-cell:hover {
      transform: scale(1.04);
      z-index: 10;
      box-shadow: 0 4px 10px rgba(37, 99, 235, 0.25);
    }

    .mini-grid-cell {
      aspect-ratio: 1 / 1;
      border-radius: 2px;
    }

    .layer-btn.active {
      background-color: var(--color-forest);
      color: #FFFFFF;
      border-color: var(--color-forest);
    }

    .tab-btn.active {
      border-bottom: 2px solid var(--color-blue-primary);
      color: var(--color-blue-primary);
      font-weight: 700;
    }

    .kpi-number {
      font-feature-settings: "tnum";
      font-variant-numeric: tabular-nums;
    }
  </style>
</head>
<body class="min-h-screen flex flex-col custom-scroll">

  <!-- Top App Header -->
  <header class="border-b border-[var(--border-main)] bg-[var(--bg-card)]/95 backdrop-blur-md sticky top-0 z-50 px-6 py-3 shadow-xs">
    <div class="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-4">
      
      <!-- Brand & Title -->
      <div class="flex items-center gap-3">
        <div class="h-10 w-10 rounded-lg bg-[var(--color-forest)] text-white flex items-center justify-center font-bold text-xl shadow-xs">
          🌾
        </div>
        <div>
          <div class="flex items-center gap-2">
            <h1 class="text-xl font-extrabold tracking-tight text-[var(--color-forest-dark)]">StressSense</h1>
            <span class="text-[11px] px-2 py-0.5 rounded-full bg-[var(--color-forest-subtle)] text-[var(--color-forest)] border border-[var(--border-main)] font-semibold">Jury Presentation</span>
            <span class="text-[11px] px-2 py-0.5 rounded-full bg-blue-50 text-[var(--color-blue-primary)] border border-blue-200 font-semibold">Slide 4 Adapted</span>
          </div>
          <p class="text-xs text-[var(--text-muted)] font-medium">Adaptive Crop Stress Monitoring • Precision Drone Analytics</p>
        </div>
      </div>

      <!-- Dataset & Run Analysis Controls -->
      <div class="flex items-center gap-3 flex-wrap">
        <div class="flex items-center gap-2">
          <label for="patchSelector" class="text-xs font-bold text-[var(--color-forest)] uppercase tracking-wider">Patch:</label>
          <select id="patchSelector" onchange="onPatchSelectChange(parseInt(this.value))" class="text-xs font-semibold bg-[var(--bg-card)] border border-[var(--border-main)] text-[var(--text-title)] rounded-md px-3 py-1.5 focus:outline-none focus:ring-2 focus:ring-[var(--color-blue-primary)] shadow-xs">
            <!-- Populated dynamically with representative patches -->
          </select>
        </div>
        
        <button id="btnRunAnalysis" onclick="triggerRunAnalysis()" class="px-3.5 py-1.5 rounded-md bg-[var(--color-forest)] hover:bg-[var(--color-forest-light)] text-white text-xs font-bold shadow-xs transition-all flex items-center gap-1.5 cursor-pointer">
          <span>▶</span> Run Analysis
        </button>
      </div>

      <!-- Status Indicator & Mode Switcher -->
      <div class="flex items-center gap-3">
        <div class="hidden md:flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[var(--color-forest-subtle)] border border-[var(--border-main)] text-[11px] text-[var(--color-forest)] font-medium">
          <span class="h-2 w-2 rounded-full bg-[var(--color-stress-healthy)] animate-pulse"></span>
          <span>Engine: Spark 3.5.3 (640 Calibrated)</span>
        </div>

        <!-- Mode Toggle Pill -->
        <div class="flex bg-[var(--bg-card-subtle)] p-0.5 rounded-lg border border-[var(--border-main)] text-xs font-semibold">
          <button id="btnModePres" onclick="switchViewMode('presentation')" class="px-3 py-1 rounded-md bg-white text-[var(--color-forest)] shadow-xs transition-all cursor-pointer">
            Presentation
          </button>
          <button id="btnModeDetail" onclick="switchViewMode('detailed')" class="px-3 py-1 rounded-md text-[var(--text-muted)] hover:text-[var(--text-title)] transition-all cursor-pointer">
            Detailed Mode
          </button>
        </div>
      </div>

    </div>
  </header>

  <!-- ============================================================ -->
  <!-- MAIN PRESENTATION VIEW (Default Clean Landing View for Jury) -->
  <!-- ============================================================ -->
  <main id="presentationView" class="max-w-7xl mx-auto w-full px-6 py-6 space-y-6 flex-1">

    <!-- Active Patch Metadata Banner -->
    <div class="panel-card px-5 py-3.5 flex flex-wrap items-center justify-between gap-3 bg-white">
      <div class="flex items-center gap-3">
        <span class="h-3 w-3 rounded-full bg-[var(--color-blue-primary)]"></span>
        <div>
          <h2 id="presPatchTitle" class="text-base font-extrabold text-[var(--color-forest-dark)] leading-tight">Standing Water (Contiguous Flood)</h2>
          <p id="presPatchMeta" class="text-xs text-[var(--text-muted)] font-mono">Patch: 1FXQRCFNY_2000-3000-2512-3512_p256_128 | Split: val | Field: 10</p>
        </div>
      </div>
      <div class="flex items-center gap-2">
        <span id="presPatchBadge" class="px-2.5 py-1 rounded-full text-xs font-bold bg-rose-50 text-rose-700 border border-rose-200">
          Severe Localized Stress
        </span>
        <span id="presGtBadge" class="px-2.5 py-1 rounded-full text-xs font-bold bg-emerald-50 text-emerald-700 border border-emerald-200">
          Ground Truth Verified
        </span>
      </div>
    </div>

    <!-- Main 2-Column Workspace -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
      
      <!-- LEFT PANEL: Crop Stress Visualization -->
      <section class="panel-card p-5 space-y-4 flex flex-col">
        <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-3">
          <div>
            <h3 class="text-sm font-bold text-[var(--color-forest)] uppercase tracking-wider">Crop Stress Visualization</h3>
            <p id="activeLayerLabel" class="text-xs text-[var(--text-muted)]">RSDI Empirical Contrast Heatmap</p>
          </div>
          
          <!-- Layer Switcher Pills -->
          <div class="flex flex-wrap gap-1 bg-[var(--bg-card-subtle)] p-1 rounded-lg border border-[var(--border-main)] text-xs">
            <button onclick="changeLayer('rgb')" id="btnLayerRgb" class="layer-btn px-2.5 py-1 rounded text-xs font-semibold text-[var(--text-muted)] hover:text-[var(--text-title)] transition-all">RGB</button>
            <button onclick="changeLayer('nir')" id="btnLayerNir" class="layer-btn px-2.5 py-1 rounded text-xs font-semibold text-[var(--text-muted)] hover:text-[var(--text-title)] transition-all">NIR</button>
            <button onclick="changeLayer('rsdi')" id="btnLayerRsdi" class="layer-btn active px-2.5 py-1 rounded text-xs font-semibold transition-all">RSDI Heatmap</button>
            <button onclick="changeLayer('gt')" id="btnLayerGt" class="layer-btn px-2.5 py-1 rounded text-xs font-semibold text-[var(--text-muted)] hover:text-[var(--text-title)] transition-all">Ground Truth</button>
          </div>
        </div>

        <!-- Image Container (360x360 px, centered, crisp) -->
        <div class="relative w-full max-w-[380px] mx-auto aspect-square rounded-lg overflow-hidden border border-[var(--border-main)] bg-slate-900 shadow-inner flex items-center justify-center">
          <img id="patchBaseImage" src="" alt="Crop Stress Image" class="w-full h-full object-cover">
          <img id="patchGtOverlay" src="" alt="Ground Truth Overlay" class="absolute inset-0 w-full h-full object-cover opacity-60 hidden pointer-events-none">
          
          <!-- Layer watermark badge -->
          <div id="layerWatermark" class="absolute bottom-2 left-2 bg-black/60 text-white text-[10px] font-mono px-2 py-0.5 rounded backdrop-blur-xs">
            RSDI Band
          </div>
        </div>

        <!-- RSDI Stress Scale Legend Bar -->
        <div class="space-y-1.5 pt-1">
          <div class="flex justify-between text-[11px] font-semibold text-[var(--text-muted)]">
            <span class="text-emerald-700">Healthy Canopy (&gt;0.40)</span>
            <span class="text-amber-700">Moderate Stress (0.25–0.40)</span>
            <span class="text-rose-700">Severe Stress (&lt;0.25)</span>
          </div>
          <div class="h-2.5 w-full rounded-full bg-gradient-to-r from-emerald-500 via-amber-400 to-rose-600 border border-[var(--border-main)]"></div>
          <p class="text-[11px] text-[var(--text-muted)] italic text-center">
            Empirical Relative Stress Deficit Index (RSDI) computed locally per canopy region.
          </p>
        </div>
      </section>

      <!-- RIGHT PANEL: Adaptive Spatial Sampling (4x4 Grid matching Slide 4) -->
      <section class="panel-card p-5 space-y-4 flex flex-col">
        <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-3">
          <div>
            <h3 class="text-sm font-bold text-[var(--color-forest)] uppercase tracking-wider">Adaptive Spatial Sampling (4×4 Grid)</h3>
            <p class="text-xs text-[var(--text-muted)]">Blue: Selected for transmission • Grey: Skipped healthy canopy</p>
          </div>
          <span id="presSamplingReadout" class="px-2.5 py-1 rounded-full text-xs font-bold bg-blue-50 text-[var(--color-blue-primary)] border border-blue-200">
            Selected: 6 / 16 Regions (37.5%)
          </span>
        </div>

        <!-- 4x4 Grid Container (Matching Slide 4) -->
        <div class="w-full max-w-[380px] mx-auto aspect-square p-2 bg-[var(--bg-card-subtle)] rounded-lg border border-[var(--border-main)] shadow-inner">
          <div id="spatialGridOverlay" class="grid grid-cols-4 grid-rows-4 gap-2 w-full h-full">
            <!-- 16 Grid Cells Rendered Dynamically -->
          </div>
        </div>

        <!-- Clickable Inspected Region Detail Sub-Card -->
        <div class="p-3.5 rounded-lg bg-white border border-[var(--border-main)] shadow-xs space-y-2">
          <div class="flex items-center justify-between">
            <div class="flex items-center gap-2">
              <span class="h-2 w-2 rounded-full bg-[var(--color-blue-primary)]"></span>
              <span id="inspectedRegionId" class="text-xs font-bold font-mono text-[var(--color-forest-dark)]">Region reg_05</span>
              <span id="regCoord" class="text-[11px] text-[var(--text-muted)] font-mono">(Row 1, Col 1)</span>
            </div>
            <button id="btnToggleManual" onclick="toggleSelectedRegionManual()" class="px-2 py-0.5 rounded text-[11px] font-semibold bg-blue-50 hover:bg-blue-100 text-[var(--color-blue-primary)] border border-blue-200 transition-all cursor-pointer">
              Toggle Manual Selection
            </button>
          </div>

          <div class="grid grid-cols-2 gap-2 text-xs">
            <div>
              <span class="text-[var(--text-muted)]">RSDI Score:</span>
              <span id="regRsdi" class="font-bold font-mono text-[var(--text-title)]">0.1842</span>
            </div>
            <div>
              <span class="text-[var(--text-muted)]">Stress Tier:</span>
              <span id="regTier" class="font-bold text-rose-600">HIGH STRESS</span>
            </div>
            <div>
              <span class="text-[var(--text-muted)]">Ground Truth:</span>
              <span id="regGt" class="font-bold text-[var(--color-forest-dark)]">standing_water (84.2%)</span>
            </div>
            <div>
              <span class="text-[var(--text-muted)]">Status:</span>
              <span id="regStatus" class="font-bold text-[var(--color-blue-primary)]">ALGORITHM SELECTED</span>
            </div>
          </div>
        </div>
      </section>

    </div>

    <!-- Sampling Controls (Clean, Compact Bar) -->
    <section class="panel-card p-5 space-y-4">
      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-2.5">
        <h3 class="text-xs font-bold text-[var(--color-forest)] uppercase tracking-wider">Dynamic Sampling Parameters &amp; Re-simulation</h3>
        <span class="text-[11px] text-[var(--text-muted)]">Adjusting sliders dynamically re-runs priority selection in real-time</span>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-4 gap-6 items-center">
        
        <!-- Budget Slider -->
        <div class="space-y-1.5">
          <div class="flex justify-between text-xs font-bold">
            <span class="text-[var(--color-forest)]">Sampling Budget:</span>
            <span id="budgetSliderVal" class="text-[var(--color-blue-primary)] font-mono">37.5% (6 cells)</span>
          </div>
          <input id="budgetRatioSlider" type="range" min="10" max="60" step="2.5" value="37.5" oninput="updateInteractiveBudget(this.value)" class="w-full accent-[var(--color-blue-primary)] cursor-pointer">
          <div class="flex justify-between text-[10px] text-[var(--text-muted)]">
            <span>10% (High Reduction)</span>
            <span>60% (High Coverage)</span>
          </div>
        </div>

        <!-- Exploration Rate Slider -->
        <div class="space-y-1.5">
          <div class="flex justify-between text-xs font-bold">
            <span class="text-[var(--color-forest)]">Exploration Rate:</span>
            <span id="explorSliderVal" class="text-[var(--color-blue-primary)] font-mono">10% (1 cell)</span>
          </div>
          <input id="explorationSlider" type="range" min="0" max="20" step="5" value="10" oninput="updateInteractiveExploration(this.value)" class="w-full accent-[var(--color-blue-primary)] cursor-pointer">
          <div class="flex justify-between text-[10px] text-[var(--text-muted)]">
            <span>0% (Exploit Only)</span>
            <span>20% (Max Diversity)</span>
          </div>
        </div>

        <!-- Category Overlap Threshold Pills -->
        <div class="space-y-1.5">
          <div class="text-xs font-bold text-[var(--color-forest)]">Category Overlap Threshold:</div>
          <div id="thresholdToggleGroup" class="flex gap-1 bg-[var(--bg-card-subtle)] p-1 rounded-md border border-[var(--border-main)]">
            <button onclick="selectThreshold('0%')" class="px-2.5 py-0.5 rounded text-xs font-mono font-medium text-[var(--text-muted)] hover:text-black transition-all">0%</button>
            <button onclick="selectThreshold('5%')" class="px-2.5 py-0.5 rounded text-xs font-mono font-medium text-[var(--text-muted)] hover:text-black transition-all">5%</button>
            <button onclick="selectThreshold('10%')" class="px-2.5 py-0.5 rounded text-xs font-mono font-bold bg-[var(--color-forest)] text-white transition-all">10%</button>
            <button onclick="selectThreshold('20%')" class="px-2.5 py-0.5 rounded text-xs font-mono font-medium text-[var(--text-muted)] hover:text-black transition-all">20%</button>
          </div>
        </div>

        <!-- Action Buttons -->
        <div class="flex items-center gap-2 pt-2 md:pt-0">
          <button onclick="triggerReSimulation()" class="flex-1 py-2 px-3 rounded-md bg-[var(--color-blue-primary)] hover:bg-[var(--color-blue-dark)] text-white text-xs font-bold shadow-xs transition-all cursor-pointer text-center">
            ↺ Re-simulate
          </button>
          <button onclick="resetManualOverrides()" class="py-2 px-3 rounded-md bg-[var(--bg-card-subtle)] hover:bg-[#E2E8F0] text-[var(--text-muted)] hover:text-black text-xs font-semibold border border-[var(--border-main)] transition-all cursor-pointer">
            Reset
          </button>
        </div>

      </div>
    </section>

    <!-- Results Summary (Exactly 4 Prominent KPI Cards matching Slide 4) -->
    <section class="space-y-3">
      <div class="flex items-center justify-between">
        <h3 class="text-xs font-bold text-[var(--color-forest)] uppercase tracking-wider">Evaluation Metrics Summary (Slide 4 Readouts)</h3>
        <span class="text-[11px] text-[var(--text-muted)]">Live patch simulation compared with 640-patch fleet benchmarks</span>
      </div>

      <div class="grid grid-cols-2 md:grid-cols-4 gap-4">
        
        <!-- KPI 1: Sampling Reduction -->
        <div class="panel-card p-4 flex flex-col justify-between border-l-4 border-l-[var(--color-forest)]">
          <span class="text-xs font-bold text-[var(--text-muted)] uppercase tracking-wide">Sampling Reduction</span>
          <div class="my-2">
            <span id="dynCanopyRed" class="kpi-number text-3xl font-extrabold text-[var(--color-forest-dark)]">62.5%</span>
          </div>
          <p id="dynCanopyRedSub" class="text-[11px] text-[var(--text-muted)]">10 of 16 canopy regions omitted</p>
        </div>

        <!-- KPI 2: Anomaly Recall -->
        <div class="panel-card p-4 flex flex-col justify-between border-l-4 border-l-[var(--color-blue-primary)]">
          <span class="text-xs font-bold text-[var(--text-muted)] uppercase tracking-wide">Anomaly Recall</span>
          <div class="my-2">
            <span id="dynGtRecall" class="kpi-number text-3xl font-extrabold text-[var(--color-blue-primary)]">100.0%</span>
          </div>
          <p id="dynGtRecallSub" class="text-[11px] text-[var(--text-muted)]">All 3 stress regions captured</p>
        </div>

        <!-- KPI 3: Estimated Energy Savings -->
        <div class="panel-card p-4 flex flex-col justify-between border-l-4 border-l-[var(--color-forest-light)]">
          <span class="text-xs font-bold text-[var(--text-muted)] uppercase tracking-wide">Estimated Energy Savings</span>
          <div class="my-2">
            <span id="dynEnergySavings" class="kpi-number text-3xl font-extrabold text-[var(--color-forest-light)]">58.2%</span>
          </div>
          <p id="dynEnergySavingsSub" class="text-[11px] text-[var(--text-muted)]">313.1 J vs 834.9 J transmission</p>
        </div>

        <!-- KPI 4: Selected Regions Count -->
        <div class="panel-card p-4 flex flex-col justify-between border-l-4 border-l-slate-600">
          <span class="text-xs font-bold text-[var(--text-muted)] uppercase tracking-wide">Selected Regions</span>
          <div class="my-2">
            <span id="dynKCount" class="kpi-number text-3xl font-extrabold text-[var(--color-forest-dark)]">6 / 16</span>
          </div>
          <p class="text-[11px] text-[var(--text-muted)]">Within 37.5% budget limit</p>
        </div>

      </div>
    </section>

    <!-- Strategy Comparison (3 Side-by-Side Spatial Mini-Grids) -->
    <section class="panel-card p-5 space-y-4">
      <div class="border-b border-[var(--border-subtle)] pb-2.5">
        <h3 class="text-sm font-bold text-[var(--color-forest)] uppercase tracking-wider">Strategy Comparison: Full Uniform vs. Equal-Budget vs. StressSense</h3>
        <p class="text-xs text-[var(--text-muted)]">Demonstrating why adaptive sampling captures localized crop stress while equal-budget random downsampling fails.</p>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-3 gap-6">
        
        <!-- Strategy 1: Full Uniform -->
        <div class="p-4 rounded-lg bg-[var(--bg-card-subtle)] border border-[var(--border-main)] flex flex-col items-center space-y-3">
          <div class="text-center">
            <h4 class="text-xs font-bold text-[var(--text-title)] uppercase tracking-wider">1. Full Uniform (Baseline)</h4>
            <span class="text-[11px] text-[var(--text-muted)]">16 / 16 Regions (100% Transmission)</span>
          </div>
          <div class="w-32 h-32 p-1.5 bg-white rounded border border-[var(--border-main)] shadow-inner">
            <div id="gridFullUniform" class="grid grid-cols-4 grid-rows-4 gap-1 w-full h-full">
              <!-- Rendered via JS -->
            </div>
          </div>
          <div class="text-center space-y-1">
            <p class="text-xs font-bold text-slate-700">0% Energy Savings</p>
            <p class="text-[11px] text-[var(--text-muted)]">Excessive transmission of redundant healthy canopy data.</p>
          </div>
        </div>

        <!-- Strategy 2: Equal-Budget Uniform -->
        <div class="p-4 rounded-lg bg-[var(--bg-card-subtle)] border border-[var(--border-main)] flex flex-col items-center space-y-3">
          <div class="text-center">
            <h4 class="text-xs font-bold text-[var(--text-title)] uppercase tracking-wider">2. Equal-Budget (Uniform/Random)</h4>
            <span class="text-[11px] text-[var(--text-muted)]">6 / 16 Regions (37.5% Budget)</span>
          </div>
          <div class="w-32 h-32 p-1.5 bg-white rounded border border-[var(--border-main)] shadow-inner">
            <div id="gridEqualBudget" class="grid grid-cols-4 grid-rows-4 gap-1 w-full h-full">
              <!-- Rendered via JS -->
            </div>
          </div>
          <div class="text-center space-y-1">
            <p id="cmpEqualRecall" class="text-xs font-bold text-amber-700">33.3% Anomaly Recall</p>
            <p class="text-[11px] text-[var(--text-muted)]">Blind downsampling misses localized high-stress anomalies.</p>
          </div>
        </div>

        <!-- Strategy 3: StressSense Adaptive -->
        <div class="p-4 rounded-lg bg-blue-50/50 border border-blue-200 flex flex-col items-center space-y-3 shadow-xs">
          <div class="text-center">
            <h4 class="text-xs font-bold text-[var(--color-blue-primary)] uppercase tracking-wider">3. StressSense Adaptive (Proposed)</h4>
            <span class="text-[11px] text-[var(--color-blue-dark)] font-semibold">6 / 16 Regions (37.5% Budget)</span>
          </div>
          <div class="w-32 h-32 p-1.5 bg-white rounded border border-blue-300 shadow-inner">
            <div id="gridStressSense" class="grid grid-cols-4 grid-rows-4 gap-1 w-full h-full">
              <!-- Rendered via JS -->
            </div>
          </div>
          <div class="text-center space-y-1">
            <p id="cmpAdaptRecall" class="text-xs font-bold text-emerald-700">100.0% Anomaly Recall</p>
            <p class="text-[11px] text-[var(--text-muted)] font-medium">Guarantees high-stress capture + saves 58.2% energy.</p>
          </div>
        </div>

      </div>
    </section>

    <!-- Three Feature Explanations (Bottom Strip matching Slide 4) -->
    <section class="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
      
      <!-- Feature 1 -->
      <div class="panel-card p-4 space-y-1.5 border-t-4 border-t-[var(--color-forest)]">
        <div class="flex items-center gap-2">
          <span class="text-xs font-bold text-[var(--color-forest)] font-mono">01</span>
          <h4 class="text-xs font-bold text-[var(--color-forest-dark)] uppercase tracking-wider">Crop Stress Analysis</h4>
        </div>
        <p class="text-xs text-[var(--text-muted)] leading-relaxed">
          Extracts RSDI-based stress information from RGB/NIR imagery to classify canopy vigor across empirical stress tiers.
        </p>
      </div>

      <!-- Feature 2 -->
      <div class="panel-card p-4 space-y-1.5 border-t-4 border-t-[var(--color-blue-primary)]">
        <div class="flex items-center gap-2">
          <span class="text-xs font-bold text-[var(--color-blue-primary)] font-mono">02</span>
          <h4 class="text-xs font-bold text-[var(--color-blue-primary)] uppercase tracking-wider">Adaptive Spatial Sampling</h4>
        </div>
        <p class="text-xs text-[var(--text-muted)] leading-relaxed">
          Selects high-priority stress regions and exploratory samples using a 3-tier heuristic while omitting uniform healthy canopy.
        </p>
      </div>

      <!-- Feature 3 -->
      <div class="panel-card p-4 space-y-1.5 border-t-4 border-t-[var(--color-forest-light)]">
        <div class="flex items-center gap-2">
          <span class="text-xs font-bold text-[var(--color-forest-light)] font-mono">03</span>
          <h4 class="text-xs font-bold text-[var(--color-forest-dark)] uppercase tracking-wider">Interactive Evaluation</h4>
        </div>
        <p class="text-xs text-[var(--text-muted)] leading-relaxed">
          Allows users to adjust sampling budget, exploration rates, and category thresholds to evaluate real-time trade-offs.
        </p>
      </div>

    </section>

  </main>

  <!-- ============================================================ -->
  <!-- DETAILED ENGINEERING MODE (For Deep Technical & Audit Proof) -->
  <!-- ============================================================ -->
  <div id="detailedView" class="hidden max-w-7xl mx-auto w-full px-6 py-6 space-y-6 flex-1">
    
    <!-- Detailed Mode Sub-Navigation -->
    <div class="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--border-main)] pb-3">
      <div class="flex items-center gap-2">
        <span class="text-xs font-bold text-[var(--color-forest)] uppercase tracking-wider">Engineering Console:</span>
        <div class="flex gap-1">
          <button onclick="switchTab('tab-overview')" class="tab-btn active px-3 py-1.5 text-xs font-medium transition-colors">Overview</button>
          <button onclick="switchTab('tab-inspector')" class="tab-btn px-3 py-1.5 text-xs font-medium text-[var(--text-muted)] transition-colors">Inspector</button>
          <button onclick="switchTab('tab-sensitivity')" class="tab-btn px-3 py-1.5 text-xs font-medium text-[var(--text-muted)] transition-colors">Sensitivity (0%-20%)</button>
          <button onclick="switchTab('tab-spark')" class="tab-btn px-3 py-1.5 text-xs font-medium text-[var(--text-muted)] transition-colors">Spark Telemetry</button>
          <button onclick="switchTab('tab-catalog')" class="tab-btn px-3 py-1.5 text-xs font-medium text-[var(--text-muted)] transition-colors">Catalog (640)</button>
          <button onclick="switchTab('tab-audit')" class="tab-btn px-3 py-1.5 text-xs font-medium text-[var(--text-muted)] transition-colors">Audit Registry</button>
        </div>
      </div>
      <button onclick="switchViewMode('presentation')" class="text-xs font-bold text-[var(--color-blue-primary)] hover:underline flex items-center gap-1 cursor-pointer">
        ← Back to Presentation Mode
      </button>
    </div>

    <!-- TAB 1: OVERVIEW -->
    <div id="tab-overview" class="tab-content space-y-6">
      <div class="panel-card p-6 space-y-4">
        <h3 class="text-base font-bold text-[var(--color-forest)]">Fleet-wide Benchmark Overview (640 Aerial Patches)</h3>
        <p class="text-xs text-[var(--text-muted)] leading-relaxed">
          Comprehensive evaluation across 640 orthomosaic patches (480 annotated, 160 unlabeled test patches).
          Statistical significance established at Bonferroni-corrected &alpha; = 0.00333 (p &lt; 0.0001).
        </p>

        <div class="grid grid-cols-2 md:grid-cols-4 gap-4 pt-2">
          <div class="p-3 bg-[var(--bg-card-subtle)] rounded border border-[var(--border-main)]">
            <span class="text-[11px] text-[var(--text-muted)] uppercase">Valid Canopy Reduction</span>
            <p class="text-2xl font-bold text-[var(--color-forest-dark)] font-mono">60.06%</p>
            <span class="text-[10px] text-[var(--text-muted)]">Median: 62.50%</span>
          </div>
          <div class="p-3 bg-[var(--bg-card-subtle)] rounded border border-[var(--border-main)]">
            <span class="text-[11px] text-[var(--text-muted)] uppercase">High-Stress Capture</span>
            <p class="text-2xl font-bold text-rose-600 font-mono">100.0%</p>
            <span class="text-[10px] text-[var(--text-muted)]">Equal-budget: 39.02%</span>
          </div>
          <div class="p-3 bg-[var(--bg-card-subtle)] rounded border border-[var(--border-main)]">
            <span class="text-[11px] text-[var(--text-muted)] uppercase">Composite Mask Recall</span>
            <p class="text-2xl font-bold text-[var(--color-blue-primary)] font-mono">48.37%</p>
            <span class="text-[10px] text-[var(--text-muted)]">Invariant across overlaps</span>
          </div>
          <div class="p-3 bg-[var(--bg-card-subtle)] rounded border border-[var(--border-main)]">
            <span class="text-[11px] text-[var(--text-muted)] uppercase">Spark Throughput</span>
            <p class="text-2xl font-bold text-[var(--color-forest)] font-mono">43.13 pps</p>
            <span class="text-[10px] text-[var(--text-muted)]">Steady-state: 52.26 pps</span>
          </div>
        </div>
      </div>
    </div>

    <!-- TAB 2: INSPECTOR -->
    <div id="tab-inspector" class="tab-content hidden space-y-6">
      <div class="panel-card p-6 space-y-4">
        <h3 class="text-base font-bold text-[var(--color-forest)]">Raw Patch &amp; Region Inspector</h3>
        <p class="text-xs text-[var(--text-muted)]">Inspect raw features for all 16 spatial tiles in the currently selected patch.</p>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border-main)] text-[var(--color-forest)]">
                <th class="py-2">Region ID</th>
                <th class="py-2">Row, Col</th>
                <th class="py-2">Valid Canopy</th>
                <th class="py-2">Mean RSDI</th>
                <th class="py-2">Stress Tier</th>
                <th class="py-2">GT Anomaly</th>
                <th class="py-2">GT % Area</th>
                <th class="py-2">Adaptive Status</th>
              </tr>
            </thead>
            <tbody id="inspectorTableBody" class="divide-y divide-[var(--border-subtle)]">
              <!-- Rendered via JS -->
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- TAB 3: SENSITIVITY -->
    <div id="tab-sensitivity" class="tab-content hidden space-y-6">
      <div class="panel-card p-6 space-y-4">
        <div class="flex items-center justify-between">
          <h3 class="text-base font-bold text-[var(--color-forest)]">Category Overlap Sensitivity (0%, 5%, 10%, 20%)</h3>
          <span class="text-xs text-[var(--text-muted)]">Default operational threshold: 10%</span>
        </div>
        <p class="text-xs text-[var(--text-muted)] leading-relaxed">
          Sensitivity sweep showing recall behavior under strict positive overlap (&gt;0%) versus inclusive thresholds (5%, 10%, 20%).
          Demonstrates denominator contraction effect where standing water recall reaches 100.0% at 20% overlap.
        </p>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border-main)] text-[var(--color-forest)]">
                <th class="py-2">Category</th>
                <th class="py-2">Patches</th>
                <th class="py-2">Qualifying Regions</th>
                <th class="py-2">Adaptive Recall</th>
                <th class="py-2">Equal-Budget Recall</th>
                <th class="py-2">Recall Gain</th>
              </tr>
            </thead>
            <tbody id="sensitivityTableBody" class="divide-y divide-[var(--border-subtle)] font-mono">
              <!-- Rendered via JS -->
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- TAB 4: SPARK TELEMETRY -->
    <div id="tab-spark" class="tab-content hidden space-y-6">
      <div class="panel-card p-6 space-y-4">
        <h3 class="text-base font-bold text-[var(--color-forest)]">Apache Spark Distributed Telemetry &amp; Scaling Audit</h3>
        <p class="text-xs text-[var(--text-muted)] leading-relaxed">
          Empirical measurements on Windows 11 under PySpark 3.5.3 across local worker configurations.
          Audited finding: Local multi-threading does not achieve speedup due to single-machine JVM overhead and CPU saturation.
        </p>
        <div class="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
          <div class="p-3 bg-[var(--bg-card-subtle)] rounded border border-[var(--border-main)]">
            <span class="text-[11px] font-bold text-[var(--color-forest)]">local[1] Baseline</span>
            <p class="text-xl font-bold font-mono text-[var(--color-forest-dark)]">43.13 pps</p>
            <p class="text-[10px] text-[var(--text-muted)]">Startup: 2.68s | Steady: 12.17s</p>
          </div>
          <div class="p-3 bg-[var(--bg-card-subtle)] rounded border border-[var(--border-main)]">
            <span class="text-[11px] font-bold text-[var(--color-forest)]">local[2] Dual Core</span>
            <p class="text-xl font-bold font-mono text-[var(--color-forest-dark)]">37.15 pps</p>
            <p class="text-[10px] text-[var(--text-muted)]">Startup: 2.76s | Steady: 14.47s</p>
          </div>
          <div class="p-3 bg-[var(--bg-card-subtle)] rounded border border-[var(--border-main)]">
            <span class="text-[11px] font-bold text-[var(--color-forest)]">local[4] Quad Core</span>
            <p class="text-xl font-bold font-mono text-[var(--color-forest-dark)]">34.46 pps</p>
            <p class="text-[10px] text-[var(--text-muted)]">Startup: 2.79s | Steady: 15.78s</p>
          </div>
        </div>
      </div>
    </div>

    <!-- TAB 5: CATALOG (640 Patches) -->
    <div id="tab-catalog" class="tab-content hidden space-y-4">
      <div class="panel-card p-6 space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <h3 class="text-base font-bold text-[var(--color-forest)]">Dataset Catalog (640 Orthomosaic Patches)</h3>
          <div class="flex items-center gap-2">
            <input id="patchSearchInput" oninput="filterPatchTable()" type="text" placeholder="Search patch ID, field, category..." class="text-xs bg-white border border-[var(--border-main)] px-3 py-1.5 rounded-md focus:outline-none focus:ring-1 focus:ring-[var(--color-blue-primary)]">
            <select id="splitFilter" onchange="filterPatchTable()" class="text-xs bg-white border border-[var(--border-main)] px-2 py-1.5 rounded-md">
              <option value="all">All Splits</option>
              <option value="train">Train</option>
              <option value="val">Val</option>
              <option value="test">Test</option>
            </select>
          </div>
        </div>

        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border-main)] text-[var(--color-forest)]">
                <th class="py-2">Patch ID</th>
                <th class="py-2">Split</th>
                <th class="py-2">Field ID</th>
                <th class="py-2">Anomaly Category</th>
                <th class="py-2">Valid Tiles</th>
                <th class="py-2">Selected K</th>
                <th class="py-2">Reduction %</th>
                <th class="py-2">Recall %</th>
                <th class="py-2">Energy (J)</th>
              </tr>
            </thead>
            <tbody id="patchTableBody" class="divide-y divide-[var(--border-subtle)] font-mono">
              <!-- Rendered via JS -->
            </tbody>
          </table>
        </div>

        <div class="flex items-center justify-between pt-2 border-t border-[var(--border-subtle)] text-xs">
          <span id="tablePageInfo" class="text-[var(--text-muted)]">Showing 1 - 15 of 640 patches</span>
          <div class="flex gap-1">
            <button id="prevPageBtn" onclick="changePage(-1)" class="px-2.5 py-1 rounded border border-[var(--border-main)] bg-white disabled:opacity-40">Previous</button>
            <button id="nextPageBtn" onclick="changePage(1)" class="px-2.5 py-1 rounded border border-[var(--border-main)] bg-white disabled:opacity-40">Next</button>
          </div>
        </div>
      </div>
    </div>

    <!-- TAB 6: AUDIT REGISTRY -->
    <div id="tab-audit" class="tab-content hidden space-y-4">
      <div class="panel-card p-6 space-y-4">
        <div class="flex items-center gap-2">
          <span class="text-lg">📜</span>
          <h3 class="text-base font-bold text-[var(--color-forest)]">Scientific Audit Registry &amp; Certification Disclosures</h3>
        </div>
        <div class="p-3 bg-amber-50 border border-amber-200 rounded-md text-xs text-amber-900 leading-relaxed space-y-1">
          <p class="font-bold">STATUS: PASS WITH SCIENTIFIC LIMITATIONS (Certified Phase 4 Final Audit)</p>
          <p>
            1. <strong>Composite Recall Invariance:</strong> Evaluated using the any-positive-pixel rule, mathematically invariant (48.37%) to category-specific thresholds.<br>
            2. <strong>Standing Water Precision:</strong> False positives are unmeasurable at the patch level without non-water ground truth masks. Precision claim retracted per audit rule 3.<br>
            3. <strong>Denominator Integrity:</strong> 480 annotated patches, 130 anomalous patches, 8,920 valid regions strictly separated from 160 unlabeled test patches.
          </p>
        </div>
      </div>
    </div>

  </div>

  <!-- Embedded JSON Payload -->
  <script id="dashboard-payload" type="application/json">__PAYLOAD_JSON__</script>

  <!-- Application Logic & Interactive Simulation Engine -->
  <script>
    // 1. Data Ingestion
    const rawData = JSON.parse(document.getElementById('dashboard-payload').textContent);
    const kpis = rawData.kpis;
    const patchTable = rawData.patch_table;
    const categorySens = rawData.category_sensitivity;
    const sparkScaling = rawData.spark_scaling;
    const repPatches = rawData.representative_patches;

    let currentRepPatchIndex = 0;
    let activeThreshold = "10%";
    let activeLayer = "rsdi";
    let selectedRegionId = null;
    let manualOverrides = {}; // region_id -> boolean

    let tableCurrentPage = 1;
    const tablePageSize = 15;
    let filteredTableData = [...patchTable];

    // 2. Initialization
    document.addEventListener("DOMContentLoaded", () => {
      populatePatchSelector();
      loadRepPatch(0);
      renderSensitivityTable("10%");
      renderPatchTable();
    });

    // 3. View Mode Switcher (Presentation Mode vs. Detailed Mode)
    function switchViewMode(mode) {
      const presView = document.getElementById("presentationView");
      const detailView = document.getElementById("detailedView");
      const btnPres = document.getElementById("btnModePres");
      const btnDetail = document.getElementById("btnModeDetail");

      if (mode === "presentation") {
        presView.classList.remove("hidden");
        detailView.classList.add("hidden");
        btnPres.className = "px-3 py-1 rounded-md bg-white text-[var(--color-forest)] shadow-xs transition-all cursor-pointer";
        btnDetail.className = "px-3 py-1 rounded-md text-[var(--text-muted)] hover:text-[var(--text-title)] transition-all cursor-pointer";
      } else {
        presView.classList.add("hidden");
        detailView.classList.remove("hidden");
        btnDetail.className = "px-3 py-1 rounded-md bg-white text-[var(--color-forest)] shadow-xs transition-all cursor-pointer";
        btnPres.className = "px-3 py-1 rounded-md text-[var(--text-muted)] hover:text-[var(--text-title)] transition-all cursor-pointer";
      }
    }

    // 4. Tab Navigation (Detailed Mode)
    function switchTab(tabId) {
      document.querySelectorAll(".tab-content").forEach(el => el.classList.add("hidden"));
      document.querySelectorAll(".tab-btn").forEach(el => {
        el.classList.remove("active");
        el.classList.add("text-[var(--text-muted)]");
      });

      const target = document.getElementById(tabId);
      if (target) target.classList.remove("hidden");

      const activeBtn = Array.from(document.querySelectorAll(".tab-btn")).find(b => b.getAttribute("onclick").includes(tabId));
      if (activeBtn) {
        activeBtn.classList.add("active");
        activeBtn.classList.remove("text-[var(--text-muted)]");
      }
    }

    // 5. Representative Patch Population
    function populatePatchSelector() {
      const selector = document.getElementById("patchSelector");
      selector.innerHTML = "";
      repPatches.forEach((p, idx) => {
        const opt = document.createElement("option");
        opt.value = idx;
        opt.textContent = `${idx + 1}. ${p.title} (${p.category})`;
        selector.appendChild(opt);
      });
    }

    function onPatchSelectChange(idx) {
      currentRepPatchIndex = idx;
      manualOverrides = {};
      loadRepPatch(idx);
    }

    function triggerRunAnalysis() {
      manualOverrides = {};
      loadRepPatch(currentRepPatchIndex);
    }

    function loadRepPatch(idx) {
      const p = repPatches[idx];
      document.getElementById("patchSelector").value = idx;
      document.getElementById("presPatchTitle").textContent = p.title;
      document.getElementById("presPatchMeta").textContent = `Patch ID: ${p.patch_id} | Split: ${p.split} | Field: ${p.field_id}`;
      
      const badge = document.getElementById("presPatchBadge");
      badge.textContent = p.category.replace('_', ' ').toUpperCase();

      const gtBadge = document.getElementById("presGtBadge");
      if (p.split === 'test') {
        gtBadge.textContent = "Unlabeled Test Split (No GT)";
        gtBadge.className = "px-2.5 py-1 rounded-full text-xs font-bold bg-amber-50 text-amber-700 border border-amber-200";
      } else {
        gtBadge.textContent = "Ground Truth Verified";
        gtBadge.className = "px-2.5 py-1 rounded-full text-xs font-bold bg-emerald-50 text-emerald-700 border border-emerald-200";
      }

      // Update layer imagery
      updateLayerImages(p);

      // Default inspected region: first valid region
      const firstValid = p.regions.find(r => r.is_valid) || p.regions[0];
      inspectRegion(firstValid);

      // Run dynamic simulation
      runInteractiveSimulation(p);

      // Render raw inspector table
      renderInspectorTable(p);
    }

    function updateLayerImages(p) {
      const baseImg = document.getElementById("patchBaseImage");
      const gtImg = document.getElementById("patchGtOverlay");
      const watermark = document.getElementById("layerWatermark");

      if (activeLayer === "rsdi") {
        baseImg.src = p.rsdi_b64;
        gtImg.classList.add("hidden");
        watermark.textContent = "RSDI Heatmap";
      } else if (activeLayer === "rgb") {
        baseImg.src = p.rgb_b64;
        gtImg.classList.add("hidden");
        watermark.textContent = "RGB Aerial Band";
      } else if (activeLayer === "nir") {
        baseImg.src = p.nir_b64;
        gtImg.classList.add("hidden");
        watermark.textContent = "Near-Infrared (NIR)";
      } else if (activeLayer === "gt") {
        baseImg.src = p.rgb_b64;
        if (p.gt_b64) {
          gtImg.src = p.gt_b64;
          gtImg.classList.remove("hidden");
          watermark.textContent = "RGB + Ground Truth Overlay";
        } else {
          gtImg.classList.add("hidden");
          watermark.textContent = "No Ground Truth Mask Available";
        }
      }
    }

    function changeLayer(val) {
      activeLayer = val;
      const labelMap = {
        "rsdi": "RSDI Empirical Contrast Heatmap",
        "rgb": "RGB Aerial Imagery",
        "nir": "Near-Infrared (NIR) Band",
        "gt": "Ground-Truth Anomaly Mask Overlay"
      };
      document.getElementById("activeLayerLabel").textContent = labelMap[val] || val;

      // Update button active states
      document.querySelectorAll(".layer-btn").forEach(btn => btn.classList.remove("active"));
      if (val === "rgb") document.getElementById("btnLayerRgb").classList.add("active");
      if (val === "nir") document.getElementById("btnLayerNir").classList.add("active");
      if (val === "rsdi") document.getElementById("btnLayerRsdi").classList.add("active");
      if (val === "gt") document.getElementById("btnLayerGt").classList.add("active");

      updateLayerImages(repPatches[currentRepPatchIndex]);
    }

    // 6. Interactive Spatial Grid & Dynamic Simulation
    function updateInteractiveBudget(val) {
      const p = repPatches[currentRepPatchIndex];
      const validCount = p.regions.filter(r => r.is_valid).length;
      const k = Math.max(1, Math.ceil(validCount * (parseFloat(val) / 100.0)));
      document.getElementById("budgetSliderVal").textContent = `${val}% (${k} cells)`;
      runInteractiveSimulation(p);
    }

    function updateInteractiveExploration(val) {
      const p = repPatches[currentRepPatchIndex];
      const healthyCount = p.regions.filter(r => r.is_valid && r.stress_tier === 'healthy').length;
      const nExp = Math.floor(healthyCount * (parseFloat(val) / 100.0));
      document.getElementById("explorSliderVal").textContent = `${val}% (${nExp} cell${nExp === 1 ? '' : 's'})`;
      runInteractiveSimulation(p);
    }

    function triggerReSimulation() {
      runInteractiveSimulation(repPatches[currentRepPatchIndex]);
    }

    function resetManualOverrides() {
      manualOverrides = {};
      runInteractiveSimulation(repPatches[currentRepPatchIndex]);
    }

    function toggleSelectedRegionManual() {
      if (!selectedRegionId) return;
      const p = repPatches[currentRepPatchIndex];
      const r = p.regions.find(reg => reg.region_id === selectedRegionId);
      if (!r || !r.is_valid) return;

      const currentStatus = r.is_selected_adaptive;
      manualOverrides[selectedRegionId] = !currentStatus;
      runInteractiveSimulation(p);
      inspectRegion(r);
    }

    function runInteractiveSimulation(p) {
      const budgetRatio = parseFloat(document.getElementById("budgetRatioSlider").value) / 100.0;
      const explorRate = parseFloat(document.getElementById("explorationSlider").value) / 100.0;

      const validRegions = p.regions.filter(r => r.is_valid);
      const validCount = validRegions.length;
      const kBudget = Math.max(1, Math.ceil(validCount * budgetRatio));

      // Classify tiers
      const highStress = validRegions.filter(r => r.stress_tier === "high_stress");
      const modStress = validRegions.filter(r => r.stress_tier === "moderate_stress");
      const healthy = validRegions.filter(r => r.stress_tier === "healthy");

      // Sort moderate by deficit descending
      modStress.sort((a, b) => b.deficit_score - a.deficit_score);

      const selected = new Set();
      const reasons = {};

      // Priority 1: High stress guarantee
      highStress.forEach(r => {
        selected.add(r.region_id);
        reasons[r.region_id] = "high_stress_guarantee";
      });

      // Priority 2: Healthy exploration quota
      const nExplor = Math.min(Math.floor(healthy.length * explorRate), Math.max(0, kBudget - selected.size));
      for (let i = 0; i < nExplor; i++) {
        selected.add(healthy[i].region_id);
        reasons[healthy[i].region_id] = "healthy_exploration";
      }

      // Priority 3: Moderate stress by deficit
      for (let r of modStress) {
        if (selected.size >= kBudget) break;
        selected.add(r.region_id);
        reasons[r.region_id] = "moderate_stress_priority";
      }

      // Apply manual user overrides if any
      for (let regId in manualOverrides) {
        if (manualOverrides[regId] === true) {
          selected.add(regId);
          reasons[regId] = "manual_user_override";
        } else if (manualOverrides[regId] === false) {
          selected.delete(regId);
          reasons[regId] = "manual_user_omitted";
        }
      }

      // Update regions state
      p.regions.forEach(r => {
        r.is_selected_adaptive = selected.has(r.region_id);
        r.adaptive_reason = reasons[r.region_id] || (r.is_valid ? "not_selected" : "invalid_mask");
      });

      // Compute Live Metrics
      const selectedCount = selected.size;
      const reductionPct = validCount > 0 ? (((validCount - selectedCount) / validCount) * 100).toFixed(1) : "0.0";
      
      const gtRegions = validRegions.filter(r => r.gt_has_anomaly);
      let gtRecallPct = "100.0";
      if (gtRegions.length > 0) {
        const captured = gtRegions.filter(r => selected.has(r.region_id)).length;
        gtRecallPct = ((captured / gtRegions.length) * 100).toFixed(1);
      } else if (p.split === "test") {
        gtRecallPct = "N/A";
      }

      // Energy model (52.18 J per valid region transmission)
      const fullEnergy = (validCount * 52.18).toFixed(1);
      const adaptEnergy = (selectedCount * 52.18).toFixed(1);
      const energySavingsPct = validCount > 0 ? (((fullEnergy - adaptEnergy) / fullEnergy) * 100).toFixed(1) : "0.0";

      // Update KPI Cards
      document.getElementById("dynCanopyRed").textContent = `${reductionPct}%`;
      document.getElementById("dynCanopyRedSub").textContent = `${validCount - selectedCount} of ${validCount} canopy regions omitted`;

      document.getElementById("dynGtRecall").textContent = gtRecallPct === "N/A" ? "N/A" : `${gtRecallPct}%`;
      document.getElementById("dynGtRecallSub").textContent = gtRegions.length > 0
        ? `${gtRegions.filter(r => selected.has(r.region_id)).length} of ${gtRegions.length} stress zones captured`
        : (p.split === "test" ? "Unlabeled test split (no GT)" : "Uniform healthy canopy (0 anomalies)");

      document.getElementById("dynEnergySavings").textContent = `${energySavingsPct}%`;
      document.getElementById("dynEnergySavingsSub").textContent = `${adaptEnergy} J vs ${fullEnergy} J baseline`;

      document.getElementById("dynKCount").textContent = `${selectedCount} / 16`;
      document.getElementById("presSamplingReadout").textContent = `Selected: ${selectedCount} / 16 Regions (${(budgetRatio * 100).toFixed(1)}%)`;

      // Render 4x4 Spatial Grid
      render4x4Grid(p, selected, reasons);

      // Render Strategy Comparison Mini Grids
      renderStrategyComparisonGrids(p, selected, gtRegions);

      // If an inspected region is selected, refresh its details
      if (selectedRegionId) {
        const inspected = p.regions.find(r => r.region_id === selectedRegionId);
        if (inspected) inspectRegion(inspected);
      }
    }

    function render4x4Grid(p, selected, reasons) {
      const container = document.getElementById("spatialGridOverlay");
      container.innerHTML = "";

      p.regions.forEach(r => {
        const cell = document.createElement("div");
        cell.id = `cell-${r.region_id}`;
        cell.className = "grid-cell flex flex-col justify-between p-1.5 cursor-pointer border";

        const isSelected = selected.has(r.region_id);
        const isManual = reasons[r.region_id] === "manual_user_override";

        if (!r.is_valid) {
          // Non-canopy cell
          cell.className += " bg-slate-800 text-slate-500 border-slate-700 opacity-60";
          cell.innerHTML = `
            <div class="flex justify-between text-[10px] font-mono"><span>${r.region_id.replace('region_r', 'R').replace('_c', ',')}</span></div>
            <div class="text-[11px] font-mono text-center font-bold">N/A</div>
            <div class="text-[9px] text-center font-mono">Invalid</div>
          `;
        } else if (isSelected) {
          // Selected cell
          if (isManual) {
            cell.className += " bg-cyan-600 text-white border-cyan-400 border-dashed";
          } else {
            cell.className += " bg-[var(--color-blue-primary)] text-white border-[var(--color-blue-dark)] shadow-sm";
          }
          cell.innerHTML = `
            <div class="flex justify-between items-center text-[10px] font-mono font-bold">
              <span>${r.region_id.replace('region_r', 'R').replace('_c', ',')}</span>
              <span class="text-xs">✓</span>
            </div>
            <div class="text-xs font-bold font-mono text-center">${isManual ? 'MANUAL' : 'SELECTED'}</div>
            <div class="text-[10px] font-mono text-right text-blue-100">${r.mean_rsdi.toFixed(2)}</div>
          `;
        } else {
          // Unselected neutral cell
          cell.className += " bg-white text-[var(--text-muted)] border-[var(--border-main)] hover:border-slate-400";
          cell.innerHTML = `
            <div class="flex justify-between text-[10px] font-mono"><span>${r.region_id.replace('region_r', 'R').replace('_c', ',')}</span></div>
            <div class="text-[10px] font-mono text-center text-slate-400">—</div>
            <div class="text-[10px] font-mono text-right text-slate-500">${r.mean_rsdi.toFixed(2)}</div>
          `;
        }

        cell.onclick = () => inspectRegion(r);
        cell.ondblclick = () => {
          inspectRegion(r);
          toggleSelectedRegionManual();
        };

        container.appendChild(cell);
      });
    }

    function inspectRegion(r) {
      selectedRegionId = r.region_id;

      // Highlight active cell outline
      document.querySelectorAll(".grid-cell").forEach(c => c.style.outline = "");
      const activeCell = document.getElementById(`cell-${r.region_id}`);
      if (activeCell) activeCell.style.outline = "2px solid #081C15";

      document.getElementById("inspectedRegionId").textContent = `Region ${r.region_id.replace('region_', '')}`;
      document.getElementById("regCoord").textContent = `(Row ${r.row}, Col ${r.col})`;
      document.getElementById("regRsdi").textContent = r.is_valid ? r.mean_rsdi.toFixed(4) : "N/A (Non-canopy)";
      
      const tierEl = document.getElementById("regTier");
      tierEl.textContent = r.stress_tier.replace('_', ' ').toUpperCase();
      if (r.stress_tier === 'high_stress') {
        tierEl.className = "font-bold text-rose-600";
      } else if (r.stress_tier === 'moderate_stress') {
        tierEl.className = "font-bold text-amber-600";
      } else {
        tierEl.className = "font-bold text-emerald-600";
      }

      const gtEl = document.getElementById("regGt");
      if (r.gt_has_anomaly) {
        gtEl.textContent = `${r.gt_categories.join(', ') || 'Anomaly'} (${(r.gt_fraction * 100).toFixed(1)}% area)`;
        gtEl.className = "font-bold text-rose-700";
      } else {
        gtEl.textContent = "None (Healthy Canopy)";
        gtEl.className = "font-bold text-[var(--color-forest-dark)]";
      }

      const statusEl = document.getElementById("regStatus");
      if (!r.is_valid) {
        statusEl.textContent = "EXCLUDED (Non-Canopy / Border)";
        statusEl.className = "font-bold text-slate-500";
      } else if (r.is_selected_adaptive) {
        if (r.adaptive_reason === "manual_user_override") {
          statusEl.textContent = "MANUAL USER OVERRIDE";
          statusEl.className = "font-bold text-cyan-600";
        } else {
          statusEl.textContent = `SELECTED (${r.adaptive_reason.replace(/_/g, ' ').toUpperCase()})`;
          statusEl.className = "font-bold text-[var(--color-blue-primary)]";
        }
      } else {
        statusEl.textContent = "OMITTED (Uniform Healthy Canopy)";
        statusEl.className = "font-bold text-slate-500";
      }
    }

    // 7. Strategy Comparison Mini-Grids
    function renderStrategyComparisonGrids(p, selected, gtRegions) {
      // 1. Full Uniform (all 16 cells selected)
      const gridFull = document.getElementById("gridFullUniform");
      gridFull.innerHTML = "";
      for (let i = 0; i < 16; i++) {
        const cell = document.createElement("div");
        cell.className = "mini-grid-cell bg-blue-500/80 border border-blue-600";
        gridFull.appendChild(cell);
      }

      // 2. Equal-Budget Uniform (checkerboard: 6 cells)
      const gridEq = document.getElementById("gridEqualBudget");
      gridEq.innerHTML = "";
      const eqIndices = new Set([0, 3, 5, 9, 12, 15]);
      let eqCaptured = 0;
      for (let i = 0; i < 16; i++) {
        const cell = document.createElement("div");
        const r = p.regions[i];
        if (eqIndices.has(i)) {
          cell.className = "mini-grid-cell bg-slate-500 border border-slate-600";
          if (r && r.gt_has_anomaly) eqCaptured++;
        } else {
          cell.className = "mini-grid-cell bg-slate-100 border border-slate-200";
        }
        gridEq.appendChild(cell);
      }
      const eqRecall = gtRegions.length > 0 ? ((eqCaptured / gtRegions.length) * 100).toFixed(1) : "N/A";
      document.getElementById("cmpEqualRecall").textContent = eqRecall === "N/A" ? "No GT Anomalies" : `${eqRecall}% Anomaly Recall`;

      // 3. StressSense Adaptive (actual selected regions)
      const gridSS = document.getElementById("gridStressSense");
      gridSS.innerHTML = "";
      for (let i = 0; i < 16; i++) {
        const cell = document.createElement("div");
        const r = p.regions[i];
        if (selected.has(r.region_id)) {
          cell.className = "mini-grid-cell bg-[var(--color-blue-primary)] border border-blue-700 shadow-xs";
        } else {
          cell.className = "mini-grid-cell bg-slate-100 border border-slate-200";
        }
        gridSS.appendChild(cell);
      }
      const ssRecall = document.getElementById("dynGtRecall").textContent;
      document.getElementById("cmpAdaptRecall").textContent = `${ssRecall} Anomaly Recall`;
    }

    // 8. Detailed Mode Controllers
    function renderInspectorTable(p) {
      const tbody = document.getElementById("inspectorTableBody");
      tbody.innerHTML = "";
      p.regions.forEach(r => {
        const tr = document.createElement("tr");
        tr.className = "hover:bg-slate-50 transition-colors";
        tr.innerHTML = `
          <td class="py-2 font-bold font-mono text-[var(--color-forest-dark)]">${r.region_id}</td>
          <td class="py-2 font-mono">${r.row}, ${r.col}</td>
          <td class="py-2">${r.is_valid ? '<span class="text-emerald-600 font-bold">Yes</span>' : '<span class="text-slate-400">No</span>'}</td>
          <td class="py-2 font-mono">${r.is_valid ? r.mean_rsdi.toFixed(4) : 'N/A'}</td>
          <td class="py-2 font-bold">${r.stress_tier.replace('_', ' ').toUpperCase()}</td>
          <td class="py-2">${r.gt_has_anomaly ? `<span class="px-1.5 py-0.5 rounded bg-rose-100 text-rose-700 font-bold">${r.gt_categories.join(', ') || 'Anomaly'}</span>` : '<span class="text-slate-400">None</span>'}</td>
          <td class="py-2 font-mono">${(r.gt_fraction * 100).toFixed(1)}%</td>
          <td class="py-2 font-bold ${r.is_selected_adaptive ? 'text-[var(--color-blue-primary)]' : 'text-slate-400'}">${r.is_selected_adaptive ? 'SELECTED' : 'OMITTED'}</td>
        `;
        tbody.appendChild(tr);
      });
    }

    function selectThreshold(thresh) {
      activeThreshold = thresh;
      const btns = document.querySelectorAll("#thresholdToggleGroup button");
      btns.forEach(b => {
        if (b.textContent.trim() === thresh) {
          b.className = "px-2.5 py-0.5 rounded text-xs font-mono font-bold bg-[var(--color-forest)] text-white transition-all";
        } else {
          b.className = "px-2.5 py-0.5 rounded text-xs font-mono font-medium text-[var(--text-muted)] hover:text-black transition-all";
        }
      });
      renderSensitivityTable(thresh);
    }

    function renderSensitivityTable(thresh) {
      const keyMap = { "0%": "thresh_0pct", "5%": "thresh_5pct", "10%": "thresh_10pct", "20%": "thresh_20pct" };
      const tKey = keyMap[thresh] || "thresh_10pct";
      const tData = categorySens.raw_data[tKey].categories;
      const tbody = document.getElementById("sensitivityTableBody");
      tbody.innerHTML = "";

      for (let cat in tData) {
        const c = tData[cat];
        const gain = (c.adaptive_recall_mean - c.equal_recall_mean).toFixed(2);
        const gainSign = gain >= 0 ? `+${gain}%` : `${gain}%`;
        const gainColor = gain >= 0 ? "text-emerald-700 font-bold" : "text-rose-700 font-bold";

        const tr = document.createElement("tr");
        tr.className = "hover:bg-slate-50 transition-colors";
        tr.innerHTML = `
          <td class="py-2 font-bold text-[var(--color-forest-dark)]">${cat}</td>
          <td class="py-2">${c.patch_count}</td>
          <td class="py-2">${c.qualifying_region_count}</td>
          <td class="py-2 font-bold text-[var(--color-blue-primary)]">${c.adaptive_recall_mean.toFixed(2)}%</td>
          <td class="py-2 text-slate-600">${c.equal_recall_mean.toFixed(2)}%</td>
          <td class="py-2 ${gainColor}">${gainSign}</td>
        `;
        tbody.appendChild(tr);
      }
    }

    function filterPatchTable() {
      const q = document.getElementById("patchSearchInput").value.toLowerCase();
      const split = document.getElementById("splitFilter").value;

      filteredTableData = patchTable.filter(p => {
        const matchQ = p.patch_id.toLowerCase().includes(q) || p.field_id.toLowerCase().includes(q) || p.categories.toLowerCase().includes(q);
        const matchSplit = split === "all" || p.split === split;
        return matchQ && matchSplit;
      });

      tableCurrentPage = 1;
      renderPatchTable();
    }

    function renderPatchTable() {
      const tbody = document.getElementById("patchTableBody");
      tbody.innerHTML = "";

      const start = (tableCurrentPage - 1) * tablePageSize;
      const end = Math.min(start + tablePageSize, filteredTableData.length);
      const pageData = filteredTableData.slice(start, end);

      pageData.forEach(p => {
        const tr = document.createElement("tr");
        tr.className = "hover:bg-slate-50 transition-colors";
        tr.innerHTML = `
          <td class="py-2 text-[var(--color-blue-primary)] font-bold">${p.patch_id}</td>
          <td class="py-2">${p.split}</td>
          <td class="py-2">${p.field_id}</td>
          <td class="py-2">${p.has_anomaly ? `<span class="px-1.5 py-0.5 rounded text-[10px] bg-rose-50 text-rose-700 border border-rose-200 font-bold">${p.categories}</span>` : '<span class="text-slate-400">none</span>'}</td>
          <td class="py-2">${p.valid_regions}</td>
          <td class="py-2 text-[var(--color-forest-dark)] font-bold">${p.k_selected}</td>
          <td class="py-2 text-emerald-700 font-bold">${p.valid_reduction_pct}%</td>
          <td class="py-2 text-[var(--color-blue-primary)] font-bold">${p.adaptive_recall_pct !== null ? p.adaptive_recall_pct + '%' : 'N/A'}</td>
          <td class="py-2 text-slate-600">${p.energy_adaptive_j} J</td>
        `;
        tbody.appendChild(tr);
      });

      document.getElementById("tablePageInfo").textContent = `Showing ${filteredTableData.length > 0 ? start + 1 : 0} - ${end} of ${filteredTableData.length} patches`;
      document.getElementById("prevPageBtn").disabled = tableCurrentPage <= 1;
      document.getElementById("nextPageBtn").disabled = end >= filteredTableData.length;
    }

    function changePage(delta) {
      tableCurrentPage += delta;
      renderPatchTable();
    }
  </script>
</body>
</html>
"""


class DashboardGenerator:
    """Generates the interactive HTML5 dashboard file for StressSense."""

    def __init__(self, data_builder: Optional[DashboardDataBuilder] = None) -> None:
        """Initialize generator."""
        self.builder = data_builder if data_builder else DashboardDataBuilder()
        self.output_dir = PROJECT_ROOT / "results" / "dashboard"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_html(self, output_path: Optional[Union[str, Path]] = None) -> Path:
        """Generate the complete self-contained HTML dashboard file."""
        target_path = Path(output_path) if output_path else self.output_dir / "index.html"
        target_path.parent.mkdir(parents=True, exist_ok=True)

        payload = self.builder.build_payload()
        payload_json = json.dumps(payload)

        html_content = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)

        with open(target_path, "w", encoding="utf-8") as fp:
            fp.write(html_content)

        return target_path


def main():
    """CLI generator test routine."""
    generator = DashboardGenerator()
    out = generator.generate_html()
    print(f"Interactive dashboard successfully generated at: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
'''

with open(generator_path, "w", encoding="utf-8") as f:
    f.write(html_code)

print(f"Successfully generated {generator_path} ({len(html_code)} bytes)")
