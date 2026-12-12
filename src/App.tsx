/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useState } from 'react';
import {
  Check,
  Code2,
  Compass,
  Cpu,
  Download,
  Moon,
  Scissors,
  Sun,
  TrendingDown,
} from 'lucide-react';
import { ArchitectureLab } from './components/ArchitectureLab';
import { BpeLab } from './components/BpeLab';
import {
  DRILL_STORAGE_KEY,
  InterviewDrills,
  TOTAL_DRILLS,
} from './components/InterviewDrills';
import { MainDestination, OverviewHome } from './components/OverviewHome';
import { PyTorchStudio } from './components/PyTorchStudio';
import { TrainingDpoLab } from './components/TrainingDpoLab';
import { MODEL_PRESETS, ModelConfig } from './lib/llmMath';
import { ThemeMode } from './lib/mermaidDiagrams';
import { buildDownloadableRepoBundle } from './lib/pytorchGenerator';

type PrimaryTab = 'overview' | 'bpe' | 'model' | 'training' | 'studio';
type StudioSubTab = 'code' | 'drills';

const CONFIG_STORAGE_KEY = 'mini_llm_lab_config_v1';
const VISITED_STORAGE_KEY = 'mini_llm_lab_visited_v1';
const THEME_STORAGE_KEY = 'mini_llm_lab_theme_v1';

const NAV_ITEMS: {
  id: PrimaryTab;
  desktopLabel: string;
  mobileLabel: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  { id: 'overview', desktopLabel: 'Overview', mobileLabel: 'Home', icon: Compass },
  { id: 'bpe', desktopLabel: 'Tokenizer', mobileLabel: 'BPE', icon: Scissors },
  { id: 'model', desktopLabel: 'Model', mobileLabel: 'Model', icon: Cpu },
  { id: 'training', desktopLabel: 'Training', mobileLabel: 'Train', icon: TrendingDown },
  { id: 'studio', desktopLabel: 'Code & Drills', mobileLabel: 'Code', icon: Code2 },
];

function loadSavedTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === 'dusk' || saved === 'paper') return saved;
  } catch {
    // Fallback to Warm Paper
  }
  return 'paper';
}

function loadSavedConfig(): ModelConfig {
  try {
    const raw = localStorage.getItem(CONFIG_STORAGE_KEY);
    if (!raw) return MODEL_PRESETS['15m'];
    const parsed = JSON.parse(raw) as Partial<ModelConfig>;
    if (
      typeof parsed.dModel === 'number' &&
      typeof parsed.nLayers === 'number' &&
      typeof parsed.nHeads === 'number' &&
      typeof parsed.nKvHeads === 'number' &&
      typeof parsed.dFf === 'number' &&
      typeof parsed.vocabSize === 'number' &&
      typeof parsed.maxSeqLen === 'number'
    ) {
      return {
        ...MODEL_PRESETS['15m'],
        ...parsed,
      };
    }
  } catch {
    // Fallback to default 15M preset
  }
  return MODEL_PRESETS['15m'];
}

function loadVisitedSteps(): Record<string, boolean> {
  try {
    const raw = localStorage.getItem(VISITED_STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

function loadSolvedDrillCount(): number {
  try {
    const raw = localStorage.getItem(DRILL_STORAGE_KEY);
    if (!raw) return 0;
    const parsed = JSON.parse(raw) as Record<string, boolean>;
    return Object.values(parsed).filter(Boolean).length;
  } catch {
    return 0;
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<PrimaryTab>('overview');
  const [studioTab, setStudioTab] = useState<StudioSubTab>('code');
  const [theme, setTheme] = useState<ThemeMode>(loadSavedTheme);
  const [config, setConfig] = useState<ModelConfig>(loadSavedConfig);
  const [visitedSteps, setVisitedSteps] = useState<Record<string, boolean>>(loadVisitedSteps);
  const [solvedDrillCount, setSolvedDrillCount] = useState<number>(loadSolvedDrillCount);
  const [exported, setExported] = useState(false);

  useEffect(() => {
    const isDusk = theme === 'dusk';
    document.documentElement.classList.toggle('dark', isDusk);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute('content', isDusk ? '#17191C' : '#DCD6C8');
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage quota errors
    }
  }, [theme]);

  useEffect(() => {
    try {
      localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(config));
    } catch {
      // Ignore storage quota errors
    }
  }, [config]);

  useEffect(() => {
    try {
      localStorage.setItem(VISITED_STORAGE_KEY, JSON.stringify(visitedSteps));
    } catch {
      // Ignore storage quota errors
    }
  }, [visitedSteps]);

  const navigateTo = (dest: MainDestination) => {
    if (dest === 'code') {
      setActiveTab('studio');
      setStudioTab('code');
      setVisitedSteps((prev) => ({ ...prev, code: true }));
    } else if (dest === 'drills') {
      setActiveTab('studio');
      setStudioTab('drills');
      setVisitedSteps((prev) => ({ ...prev, drills: true }));
    } else {
      setActiveTab(dest);
      if (dest !== 'overview') {
        setVisitedSteps((prev) => ({ ...prev, [dest]: true }));
      }
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handlePrimaryTabSelect = (tab: PrimaryTab) => {
    setActiveTab(tab);
    if (tab === 'studio') {
      setVisitedSteps((prev) => ({ ...prev, [studioTab]: true }));
    } else if (tab !== 'overview') {
      setVisitedSteps((prev) => ({ ...prev, [tab]: true }));
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleExportRepo = () => {
    const bundleContent = buildDownloadableRepoBundle(config);
    const blob = new Blob([bundleContent], { type: 'text/x-python;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'unpack_mini_llm_repo.py';
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    URL.revokeObjectURL(url);

    setExported(true);
    window.setTimeout(() => setExported(false), 1800);
  };

  return (
    <div className="min-h-screen flex flex-col bg-lab-bg text-lab-ink">
      {/* TOP BAR: Strictly 3 zones on Desktop; unpinned compact bar on Mobile */}
      <header className="md:sticky md:top-0 z-30 h-14 bg-lab-surface/95 backdrop-blur-sm border-b border-lab-border">
        <div className="max-w-[1200px] h-full mx-auto px-4 sm:px-6 flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => handlePrimaryTabSelect('overview')}
            className="text-[15px] font-bold tracking-tight text-lab-ink whitespace-nowrap shrink-0 hover:text-lab-accent-ink transition-colors cursor-pointer"
          >
            Mini-LLM Lab
          </button>

          <nav
            aria-label="Primary navigation"
            className="hidden md:flex h-full items-center gap-6"
          >
            {NAV_ITEMS.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handlePrimaryTabSelect(item.id)}
                  className={`relative h-full inline-flex items-center px-1 text-sm whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                    isActive
                      ? 'text-lab-ink font-semibold'
                      : 'text-lab-ink-secondary font-medium hover:text-lab-ink'
                  }`}
                >
                  {item.desktopLabel}
                  {isActive && (
                    <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-lab-accent" />
                  )}
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            onClick={handleExportRepo}
            className="min-h-[38px] px-3.5 py-1.5 rounded-lg bg-lab-accent hover:bg-lab-accent-hover text-[#F2EEE4] text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
          >
            {exported ? <Check className="w-4 h-4" /> : <Download className="w-4 h-4" />}
            <span>{exported ? 'Exported' : 'Export PyTorch'}</span>
          </button>
        </div>
      </header>

      {/* MAIN BREATHABLE CONTENT CONTAINER */}
      <main className="flex-1 w-full max-w-[1200px] mx-auto px-4 sm:px-6 pt-6 sm:pt-8 pb-8 md:pb-12">
        {activeTab === 'overview' && (
          <OverviewHome
            config={config}
            theme={theme}
            onThemeChange={setTheme}
            visitedSteps={visitedSteps}
            solvedDrillCount={solvedDrillCount}
            totalDrills={TOTAL_DRILLS}
            onNavigate={navigateTo}
            onExportRepo={handleExportRepo}
          />
        )}

        {activeTab === 'bpe' && <BpeLab onNextStep={() => navigateTo('model')} />}

        {activeTab === 'model' && (
          <ArchitectureLab
            config={config}
            setConfig={setConfig}
            onNextStep={() => navigateTo('training')}
          />
        )}

        {activeTab === 'training' && (
          <TrainingDpoLab config={config} onNextStep={() => navigateTo('code')} />
        )}

        {activeTab === 'studio' && (
          <div className="space-y-6 pb-4">
            <div className="space-y-1">
              <div className="text-xs font-medium text-lab-accent-ink">
                Steps 04 &amp; 05 · Implementation &amp; Mastery
              </div>
              <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-lab-ink">
                Pure PyTorch Code &amp; Whiteboard Drills
              </h1>
              <p className="text-sm text-lab-ink-secondary max-w-2xl">
                Read or export the complete 7-file pure PyTorch codebase synced to your architecture, then
                verify your understanding with exact KV-cache and DPO interview drills.
              </p>
            </div>

            <div className="flex items-center gap-1 p-1 bg-lab-track rounded-xl w-full sm:w-fit">
              <button
                type="button"
                onClick={() => {
                  setStudioTab('code');
                  setVisitedSteps((prev) => ({ ...prev, code: true }));
                }}
                className={`min-h-[40px] flex-1 sm:flex-initial px-4 py-2 rounded-lg text-xs sm:text-sm font-medium whitespace-nowrap transition-colors cursor-pointer ${
                  studioTab === 'code'
                    ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                    : 'text-lab-ink-secondary hover:text-lab-ink'
                }`}
              >
                Pure PyTorch Code &amp; README (8 files)
              </button>
              <button
                type="button"
                onClick={() => {
                  setStudioTab('drills');
                  setVisitedSteps((prev) => ({ ...prev, drills: true }));
                }}
                className={`min-h-[40px] flex-1 sm:flex-initial px-4 py-2 rounded-lg text-xs sm:text-sm font-medium whitespace-nowrap transition-colors cursor-pointer ${
                  studioTab === 'drills'
                    ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                    : 'text-lab-ink-secondary hover:text-lab-ink'
                }`}
              >
                Interview Drills ({solvedDrillCount}/{TOTAL_DRILLS})
              </button>
            </div>

            {studioTab === 'code' ? (
              <PyTorchStudio config={config} />
            ) : (
              <InterviewDrills onProgressChange={setSolvedDrillCount} />
            )}
          </div>
        )}
      </main>

      {/* QUIET FOOTER WITH PERSISTENT WARM PAPER / SOFT DUSK THEME SWITCHER */}
      <footer className="border-t border-lab-border bg-lab-surface pb-20 md:pb-0">
        <div className="max-w-[1200px] mx-auto px-4 sm:px-6 py-4 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-lab-ink-muted">
          <div className="flex flex-wrap items-center justify-center sm:justify-start gap-x-3 gap-y-1">
            <span>Mini-LLM Lab · Open-Source Pure PyTorch Transformer Workbook</span>
            <span className="hidden lg:inline font-mono tabular-nums text-lab-ink-muted/80">
              · BPE · RoPE · GQA · KV-Cache · SFT · DPO
            </span>
          </div>

          <div
            role="group"
            aria-label="Reading theme"
            className="inline-flex items-center gap-1 p-1 bg-lab-track rounded-lg shrink-0"
          >
            <button
              type="button"
              aria-pressed={theme === 'paper'}
              onClick={() => setTheme('paper')}
              className={`min-h-[32px] px-2.5 rounded-md text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
                theme === 'paper'
                  ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                  : 'text-lab-ink-secondary hover:text-lab-ink'
              }`}
            >
              <Sun className="w-3.5 h-3.5" />
              <span>Warm Paper</span>
            </button>
            <button
              type="button"
              aria-pressed={theme === 'dusk'}
              onClick={() => setTheme('dusk')}
              className={`min-h-[32px] px-2.5 rounded-md text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
                theme === 'dusk'
                  ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                  : 'text-lab-ink-secondary hover:text-lab-ink'
              }`}
            >
              <Moon className="w-3.5 h-3.5" />
              <span>Soft Dusk</span>
            </button>
          </div>
        </div>
      </footer>

      {/* STICKY MOBILE BOTTOM NAVIGATION BAR (56px height = ~7% viewport, comfortable thumb zone) */}
      <nav
        aria-label="Mobile navigation"
        className="md:hidden fixed bottom-0 left-0 right-0 z-40 bg-lab-surface/95 backdrop-blur-md border-t border-lab-border pb-safe"
      >
        <div className="grid grid-cols-5 h-14">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handlePrimaryTabSelect(item.id)}
                className={`flex flex-col items-center justify-center gap-0.5 transition-colors cursor-pointer ${
                  isActive
                    ? 'text-lab-accent-ink font-semibold'
                    : 'text-lab-ink-muted hover:text-lab-ink'
                }`}
              >
                <Icon className="w-5 h-5" />
                <span className="text-[11px] leading-none tracking-tight">{item.mobileLabel}</span>
              </button>
            );
          })}
        </div>
      </nav>
    </div>
  );
}
