import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Check, Copy, Download, FileCode2 } from 'lucide-react';
import { ModelConfig } from '../lib/llmMath';
import { buildDownloadableRepoBundle, generatePyTorchProject } from '../lib/pytorchGenerator';
import { PyTorchCodeSkeleton, useComputeSkeleton } from './LabSkeletons';

interface PyTorchStudioProps {
  config: ModelConfig;
}

export const PyTorchStudio: React.FC<PyTorchStudioProps> = ({ config }) => {
  const files = useMemo(() => generatePyTorchProject(config), [config]);
  const [selectedName, setSelectedName] = useState(files[2].filename); // Default to model.py
  const [copied, setCopied] = useState(false);
  const { isComputing, triggerCompute } = useComputeSkeleton(210);
  const isFirstRender = useRef(true);

  useEffect(() => {
    if (isFirstRender.current) {
      isFirstRender.current = false;
      return;
    }
    triggerCompute(220);
  }, [config, triggerCompute]);

  const handleSelectFile = (filename: string) => {
    if (filename === selectedName) return;
    setSelectedName(filename);
    triggerCompute(180);
  };

  const activeFile = files.find((f) => f.filename === selectedName) || files[0];
  const lines = activeFile.code.split('\n');

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard errors in restricted contexts
    }
  };

  const triggerDownload = (filename: string, content: string) => {
    const mimeType = filename.endsWith('.md')
      ? 'text/markdown;charset=utf-8'
      : 'text/x-python;charset=utf-8';
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4">
      {/* Mobile Compact Horizontal File Picker */}
      <div className="lg:hidden space-y-3">
        <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-1">
          {files.map((file) => {
            const active = file.filename === activeFile.filename;
            return (
              <button
                key={file.filename}
                type="button"
                onClick={() => handleSelectFile(file.filename)}
                className={`min-h-[40px] px-3.5 py-2 rounded-lg border font-mono text-xs whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                  active
                    ? 'bg-lab-accent text-[#F2EEE4] border-lab-accent font-semibold'
                    : 'bg-lab-surface text-lab-ink-secondary border-lab-border hover:bg-lab-panel'
                }`}
              >
                {file.filename}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={() =>
            triggerDownload('unpack_mini_llm_repo.py', buildDownloadableRepoBundle(config))
          }
          className="w-full min-h-[44px] px-4 py-2.5 rounded-lg bg-lab-cta hover:bg-lab-cta-hover text-lab-cta-ink text-xs sm:text-sm font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
        >
          <Download className="w-4 h-4" />
          <span>Download Full 7-File PyTorch Bundle (.py)</span>
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Desktop File Navigator */}
        <aside className="hidden lg:block lg:col-span-4 bg-lab-surface border border-lab-border rounded-xl p-5 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-lab-ink">Pure PyTorch Repository</h2>
            <p className="text-xs text-lab-ink-muted mt-1 leading-relaxed">
              Zero HuggingFace or TRL wrappers. All 7 files stay synced to your active model settings.
            </p>
          </div>

          <div className="divide-y divide-lab-track border border-lab-border rounded-lg overflow-hidden">
            {files.map((file) => {
              const active = file.filename === activeFile.filename;
              return (
                <button
                  key={file.filename}
                  type="button"
                  onClick={() => handleSelectFile(file.filename)}
                  className={`w-full text-left px-3.5 py-3 transition-colors cursor-pointer ${
                    active
                      ? 'bg-lab-accent-soft text-lab-ink'
                      : 'bg-lab-surface text-lab-ink-secondary hover:bg-lab-panel'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-2 font-mono text-xs font-semibold">
                      <FileCode2
                        className={`w-3.5 h-3.5 ${active ? 'text-lab-accent-ink' : 'text-lab-ink-muted'}`}
                      />
                      {file.filename}
                    </span>
                    <span className="text-[11px] text-lab-ink-muted">{file.stage}</span>
                  </div>
                  <div className="text-xs text-lab-ink-muted mt-0.5 truncate">{file.title}</div>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() =>
              triggerDownload('unpack_mini_llm_repo.py', buildDownloadableRepoBundle(config))
            }
            className="w-full min-h-[44px] py-2.5 px-4 rounded-lg bg-lab-cta hover:bg-lab-cta-hover text-lab-cta-ink text-xs font-medium flex items-center justify-center gap-2 cursor-pointer transition-colors"
          >
            <Download className="w-4 h-4" />
            <span>Download Full Repo Bundle (.py + README)</span>
          </button>

          <p className="text-xs text-lab-ink-muted leading-relaxed">
            Run <code className="font-mono text-lab-ink-secondary">python unpack_mini_llm_repo.py</code>{' '}
            locally to unpack all 7 Python scripts and the Mermaid{' '}
            <code className="font-mono text-lab-ink-secondary">README.md</code> into{' '}
            <code className="font-mono text-lab-ink-secondary">mini_llm_repo/</code>.
          </p>
        </aside>

        {/* Code Viewer */}
        <section className="lg:col-span-8 bg-lab-surface border border-lab-border rounded-xl overflow-hidden">
          <div className="px-4 sm:px-5 py-3.5 border-b border-lab-border flex flex-wrap items-center justify-between gap-3 bg-lab-panel/70">
            <div className="min-w-0">
              <div className="font-mono text-sm font-semibold text-lab-ink truncate">
                {activeFile.filename}
              </div>
              <div className="text-xs text-lab-ink-muted mt-0.5">{activeFile.summary}</div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleCopy}
                className="min-h-[40px] px-3.5 py-1.5 rounded-lg border border-lab-border bg-lab-surface hover:bg-lab-panel text-xs font-medium text-lab-ink inline-flex items-center gap-1.5 cursor-pointer"
              >
                {copied ? <Check className="w-4 h-4 text-lab-ok" /> : <Copy className="w-4 h-4" />}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
              <button
                type="button"
                onClick={() => triggerDownload(activeFile.filename, activeFile.code)}
                className="min-h-[40px] px-3.5 py-1.5 rounded-lg border border-lab-border bg-lab-surface hover:bg-lab-panel text-xs font-medium text-lab-ink inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-4 h-4" />
                <span>Save</span>
              </button>
            </div>
          </div>

          {isComputing ? (
            <PyTorchCodeSkeleton />
          ) : (
            <div className="lab-content-reveal overflow-x-auto max-h-[600px] overflow-y-auto p-3 sm:p-4 bg-lab-surface">
              <table className="w-full border-collapse font-mono text-xs leading-6">
                <tbody>
                  {lines.map((line, i) => (
                    <tr key={i} className="hover:bg-lab-panel/80">
                      <td className="w-9 pr-3 text-right select-none text-lab-ink-muted/75 tabular-nums align-top">
                        {i + 1}
                      </td>
                      <td className="whitespace-pre text-lab-ink-secondary">{line || ' '}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
