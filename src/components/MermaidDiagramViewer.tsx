import React, { useEffect, useMemo, useRef, useState } from 'react';
import mermaid from 'mermaid';
import {
  ArrowRight,
  Check,
  Code2,
  Copy,
  Download,
  FileText,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { ModelConfig } from '../lib/llmMath';
import {
  buildMermaidDiagrams,
  generateSyncedReadmeMarkdown,
  MermaidDiagramId,
  ThemeMode,
} from '../lib/mermaidDiagrams';
import { SkeletonBlock } from './LabSkeletons';

interface MermaidDiagramViewerProps {
  config: ModelConfig;
  theme: ThemeMode;
  onJumpToLab?: (lab: 'bpe' | 'model' | 'training') => void;
}

type ViewMode = 'diagram' | 'mermaid-src' | 'readme';

let initializedTheme: ThemeMode | null = null;
let globalMermaidSeq = 0;

function ensureMermaidInit(theme: ThemeMode) {
  if (initializedTheme === theme) return;
  const isDusk = theme === 'dusk';
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'antiscript',
    theme: 'base',
    fontFamily: "'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif",
    flowchart: {
      htmlLabels: true,
      curve: 'basis',
      padding: 14,
      useMaxWidth: true,
    },
    themeVariables: isDusk
      ? {
          background: '#1F2227',
          primaryColor: '#1F2F3D',
          primaryTextColor: '#E6E2D8',
          primaryBorderColor: '#5C8FB5',
          lineColor: '#8E96A4',
          secondaryColor: '#272B31',
          tertiaryColor: '#1B3028',
          clusterBkg: '#1C2026',
          clusterBorder: '#4C5360',
          fontSize: '13px',
        }
      : {
          background: '#E7E2D6',
          primaryColor: '#D4E0E8',
          primaryTextColor: '#23201B',
          primaryBorderColor: '#2A577A',
          lineColor: '#5E584D',
          secondaryColor: '#DCD6C8',
          tertiaryColor: '#D2E3DA',
          clusterBkg: '#DCD6C8',
          clusterBorder: '#A69D8D',
          fontSize: '13px',
        },
  });
  initializedTheme = theme;
}

export const MermaidDiagramViewer: React.FC<MermaidDiagramViewerProps> = ({
  config,
  theme,
  onJumpToLab,
}) => {
  const diagrams = useMemo(() => buildMermaidDiagrams(config, theme), [config, theme]);
  const readmeMarkdown = useMemo(() => generateSyncedReadmeMarkdown(config), [config]);
  const hostRef = useRef<HTMLDivElement | null>(null);

  const [activeId, setActiveId] = useState<MermaidDiagramId>('pipeline');
  const [viewMode, setViewMode] = useState<ViewMode>('diagram');
  const [zoom, setZoom] = useState(1);
  const [svgMarkup, setSvgMarkup] = useState<string>('');
  const [rendering, setRendering] = useState<boolean>(true);
  const [renderError, setRenderError] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<'mermaid' | 'readme' | null>(null);

  const activeDiagram = diagrams.find((d) => d.id === activeId) || diagrams[0];

  useEffect(() => {
    if (viewMode !== 'diagram') return;
    let cancelled = false;
    setRendering(true);
    setRenderError(null);

    const renderDiagram = async () => {
      try {
        ensureMermaidInit(theme);
        globalMermaidSeq += 1;
        // Strictly alphanumeric ID so Mermaid CSS selectors never fail in React 19
        const safeRenderId = `mini_llm_mmd_${globalMermaidSeq}`;
        const { svg } = await mermaid.render(safeRenderId, activeDiagram.code);
        if (!cancelled) {
          setSvgMarkup(svg);
          setRendering(false);
        }
      } catch (err) {
        if (!cancelled) {
          setRenderError(err instanceof Error ? err.message : 'Unable to render Mermaid diagram.');
          setRendering(false);
        }
      }
    };

    renderDiagram();

    return () => {
      cancelled = true;
    };
  }, [activeDiagram.code, theme, viewMode]);

  const handleCopyText = async (text: string, key: 'mermaid' | 'readme') => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleDownloadReadme = () => {
    const blob = new Blob([readmeMarkdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'README.md';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <section className="bg-lab-surface border border-lab-border rounded-xl p-5 sm:p-6 space-y-5">
      {/* Header Row */}
      <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-4">
        <div className="space-y-1 max-w-2xl">
          <h2 className="text-base sm:text-lg font-semibold text-lab-ink">
            Interactive Architecture &amp; Data Flow Diagrams
          </h2>
          <p className="text-sm text-lab-ink-secondary leading-relaxed">
            Rendered live with Mermaid.js and synced to your active{' '}
            <span className="font-mono text-lab-ink">
              {config.nLayers}L · {config.nHeads}Q/{config.nKvHeads}KV
            </span>{' '}
            architecture. Switch views or export the synced GitHub README below.
          </p>
        </div>

        {/* Mode Switcher */}
        <div className="flex items-center gap-1 p-1 bg-lab-track rounded-lg self-start overflow-x-auto no-scrollbar max-w-full">
          <button
            type="button"
            onClick={() => setViewMode('diagram')}
            className={`min-h-[36px] px-3 rounded-md text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
              viewMode === 'diagram'
                ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                : 'text-lab-ink-secondary hover:text-lab-ink'
            }`}
          >
            Interactive Diagram
          </button>
          <button
            type="button"
            onClick={() => setViewMode('mermaid-src')}
            className={`min-h-[36px] px-3 rounded-md text-xs font-medium whitespace-nowrap inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
              viewMode === 'mermaid-src'
                ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                : 'text-lab-ink-secondary hover:text-lab-ink'
            }`}
          >
            <Code2 className="w-3.5 h-3.5" />
            <span>Mermaid Source</span>
          </button>
          <button
            type="button"
            onClick={() => setViewMode('readme')}
            className={`min-h-[36px] px-3 rounded-md text-xs font-medium whitespace-nowrap inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
              viewMode === 'readme'
                ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                : 'text-lab-ink-secondary hover:text-lab-ink'
            }`}
          >
            <FileText className="w-3.5 h-3.5" />
            <span>GitHub README</span>
          </button>
        </div>
      </div>

      {/* Diagram Picker */}
      {viewMode !== 'readme' && (
        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar max-w-full pb-0.5">
            {diagrams.map((d) => {
              const isActive = d.id === activeDiagram.id;
              return (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => {
                    setActiveId(d.id);
                    setZoom(1);
                  }}
                  className={`min-h-[38px] px-3.5 py-1.5 rounded-lg border text-xs font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                    isActive
                      ? 'bg-lab-accent-soft border-lab-accent-border text-lab-accent-ink font-semibold'
                      : 'bg-lab-surface border-lab-border text-lab-ink-secondary hover:bg-lab-panel'
                  }`}
                >
                  {d.shortLabel}
                </button>
              );
            })}
          </div>

          {viewMode === 'diagram' && (
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(0.7, Number((z - 0.15).toFixed(2))))}
                aria-label="Zoom out diagram"
                className="min-h-[36px] min-w-[36px] rounded-lg border border-lab-border hover:bg-lab-panel text-lab-ink-secondary inline-flex items-center justify-center cursor-pointer"
              >
                <ZoomOut className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => setZoom(1)}
                aria-label="Reset diagram zoom"
                className="min-h-[36px] px-2.5 rounded-lg border border-lab-border hover:bg-lab-panel font-mono text-xs text-lab-ink-secondary tabular-nums cursor-pointer inline-flex items-center gap-1"
              >
                <span>{Math.round(zoom * 100)}%</span>
                {zoom !== 1 && <RotateCcw className="w-3 h-3 text-lab-ink-muted" />}
              </button>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(1.6, Number((z + 0.15).toFixed(2))))}
                aria-label="Zoom in diagram"
                className="min-h-[36px] min-w-[36px] rounded-lg border border-lab-border hover:bg-lab-panel text-lab-ink-secondary inline-flex items-center justify-center cursor-pointer"
              >
                <ZoomIn className="w-4 h-4" />
              </button>
            </div>
          )}
        </div>
      )}

      {/* VIEW 1: INTERACTIVE MERMAID SVG CANVAS */}
      {viewMode === 'diagram' && (
        <div className="space-y-3">
          <div className="rounded-xl border border-lab-border lab-grid-bg bg-lab-panel/75 overflow-x-auto p-4 sm:p-6 min-h-[240px]">
            {rendering ? (
              <div
                role="status"
                aria-busy="true"
                aria-label="Rendering Mermaid architecture diagram"
                className="w-full space-y-4 py-8"
              >
                <div className="flex flex-wrap justify-center gap-4">
                  {Array.from({ length: 4 }).map((_, i) => (
                    <SkeletonBlock key={i} className="h-14 w-36 rounded-lg" />
                  ))}
                </div>
                <div className="flex justify-center">
                  <SkeletonBlock className="h-4 w-56" />
                </div>
              </div>
            ) : renderError ? (
              <div className="text-sm text-lab-err text-center py-8 space-y-2">
                <div className="font-semibold">Diagram rendering failed</div>
                <div className="font-mono text-xs">{renderError}</div>
              </div>
            ) : (
              <div
                ref={hostRef}
                className="mermaid-svg-host lab-content-reveal mx-auto"
                style={{
                  width: `${Math.round(zoom * 100)}%`,
                  minWidth: activeDiagram.id === 'transformer' ? '420px' : '640px',
                }}
                dangerouslySetInnerHTML={{ __html: svgMarkup }}
              />
            )}
          </div>

          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-1">
            <div className="space-y-0.5">
              <div className="text-xs font-semibold text-lab-ink">{activeDiagram.title}</div>
              <p className="text-xs text-lab-ink-muted max-w-2xl">{activeDiagram.caption}</p>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() =>
                  handleCopyText(`\`\`\`mermaid\n${activeDiagram.code}\n\`\`\``, 'mermaid')
                }
                className="min-h-[38px] px-3 py-1.5 rounded-lg border border-lab-border hover:bg-lab-panel text-xs font-medium text-lab-ink inline-flex items-center gap-1.5 cursor-pointer"
              >
                {copiedKey === 'mermaid' ? (
                  <Check className="w-3.5 h-3.5 text-lab-ok" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>{copiedKey === 'mermaid' ? 'Copied' : 'Copy Mermaid'}</span>
              </button>
              {onJumpToLab && (
                <button
                  type="button"
                  onClick={() => onJumpToLab(activeDiagram.targetLab)}
                  className="min-h-[38px] px-3.5 py-1.5 rounded-lg bg-lab-cta hover:bg-lab-cta-hover text-lab-cta-ink text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <span>{activeDiagram.targetLabLabel}</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {/* VIEW 2: RAW MERMAID SOURCE */}
      {viewMode === 'mermaid-src' && (
        <div className="lab-content-reveal space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-lab-ink">{activeDiagram.title}</span>
            <button
              type="button"
              onClick={() =>
                handleCopyText(`\`\`\`mermaid\n${activeDiagram.code}\n\`\`\``, 'mermaid')
              }
              className="min-h-[38px] px-3.5 py-1.5 rounded-lg border border-lab-border hover:bg-lab-panel text-xs font-medium text-lab-ink inline-flex items-center gap-1.5 cursor-pointer"
            >
              {copiedKey === 'mermaid' ? (
                <Check className="w-3.5 h-3.5 text-lab-ok" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              <span>{copiedKey === 'mermaid' ? 'Copied Block' : 'Copy Mermaid Block'}</span>
            </button>
          </div>
          <pre className="p-4 rounded-xl border border-lab-border bg-lab-panel font-mono text-xs text-lab-ink overflow-x-auto leading-relaxed max-h-80 overflow-y-auto">
            {`\`\`\`mermaid\n${activeDiagram.code}\n\`\`\``}
          </pre>
        </div>
      )}

      {/* VIEW 3: LIVE GITHUB README.MD GENERATOR */}
      {viewMode === 'readme' && (
        <div className="lab-content-reveal space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="text-xs font-semibold text-lab-ink">
                GitHub README.md Generator (All 4 Live Mermaid Diagrams Included)
              </div>
              <p className="text-xs text-lab-ink-muted">
                Dynamically updates specs and Mermaid diagrams whenever you tune your Transformer
                hyperparameters.
              </p>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => handleCopyText(readmeMarkdown, 'readme')}
                className="min-h-[40px] px-3.5 py-1.5 rounded-lg border border-lab-border hover:bg-lab-panel text-xs font-medium text-lab-ink inline-flex items-center gap-1.5 cursor-pointer"
              >
                {copiedKey === 'readme' ? (
                  <Check className="w-4 h-4 text-lab-ok" />
                ) : (
                  <Copy className="w-4 h-4" />
                )}
                <span>{copiedKey === 'readme' ? 'Copied README' : 'Copy Markdown'}</span>
              </button>
              <button
                type="button"
                onClick={handleDownloadReadme}
                className="min-h-[40px] px-3.5 py-1.5 rounded-lg bg-lab-accent hover:bg-lab-accent-hover text-[#F2EEE4] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-4 h-4" />
                <span>Download README.md</span>
              </button>
            </div>
          </div>
          <pre className="p-4 rounded-xl border border-lab-border bg-lab-panel font-mono text-xs text-lab-ink overflow-x-auto leading-relaxed max-h-96 overflow-y-auto">
            {readmeMarkdown}
          </pre>
        </div>
      )}
    </section>
  );
};
