import React, { useMemo, useState } from 'react';
import { Check, Copy, Download, FileCode2 } from 'lucide-react';
import { ModelConfig } from '../lib/llmMath';
import { buildDownloadableRepoBundle, generatePyTorchProject } from '../lib/pytorchGenerator';

interface PyTorchStudioProps {
  config: ModelConfig;
}

export const PyTorchStudio: React.FC<PyTorchStudioProps> = ({ config }) => {
  const files = useMemo(() => generatePyTorchProject(config), [config]);
  const [selectedName, setSelectedName] = useState(files[2].filename); // Default to model.py
  const [copied, setCopied] = useState(false);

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
    const blob = new Blob([content], { type: 'text/x-python;charset=utf-8' });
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
                onClick={() => setSelectedName(file.filename)}
                className={`min-h-[40px] px-3.5 py-2 rounded-lg border font-mono text-xs whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                  active
                    ? 'bg-blue-600 text-white border-blue-600 font-semibold'
                    : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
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
          className="w-full min-h-[44px] px-4 py-2.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs sm:text-sm font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
        >
          <Download className="w-4 h-4" />
          <span>Download Full 7-File PyTorch Bundle (.py)</span>
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Desktop File Navigator */}
        <aside className="hidden lg:block lg:col-span-4 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-slate-950">Pure PyTorch Repository</h2>
            <p className="text-xs text-slate-500 mt-1 leading-relaxed">
              Zero HuggingFace or TRL wrappers. All 7 files stay synced to your active model settings.
            </p>
          </div>

          <div className="divide-y divide-slate-100 border border-slate-200 rounded-lg overflow-hidden">
            {files.map((file) => {
              const active = file.filename === activeFile.filename;
              return (
                <button
                  key={file.filename}
                  type="button"
                  onClick={() => setSelectedName(file.filename)}
                  className={`w-full text-left px-3.5 py-3 transition-colors cursor-pointer ${
                    active ? 'bg-blue-50 text-blue-950' : 'bg-white text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-2 font-mono text-xs font-semibold">
                      <FileCode2
                        className={`w-3.5 h-3.5 ${active ? 'text-blue-600' : 'text-slate-400'}`}
                      />
                      {file.filename}
                    </span>
                    <span className="text-[11px] text-slate-500">{file.stage}</span>
                  </div>
                  <div className="text-xs text-slate-500 mt-0.5 truncate">{file.title}</div>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() =>
              triggerDownload('unpack_mini_llm_repo.py', buildDownloadableRepoBundle(config))
            }
            className="w-full min-h-[44px] py-2.5 px-4 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-medium flex items-center justify-center gap-2 cursor-pointer transition-colors"
          >
            <Download className="w-4 h-4" />
            <span>Download Full 7-File Bundle (.py)</span>
          </button>

          <p className="text-xs text-slate-500 leading-relaxed">
            Run <code className="font-mono text-slate-700">python unpack_mini_llm_repo.py</code> locally
            to unpack all 7 scripts into <code className="font-mono text-slate-700">mini_llm_repo/</code>.
          </p>
        </aside>

        {/* Code Viewer */}
        <section className="lg:col-span-8 bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-4 sm:px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3 bg-slate-50/70">
            <div className="min-w-0">
              <div className="font-mono text-sm font-semibold text-slate-950 truncate">
                {activeFile.filename}
              </div>
              <div className="text-xs text-slate-500 mt-0.5">{activeFile.summary}</div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleCopy}
                className="min-h-[40px] px-3.5 py-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs font-medium text-slate-700 inline-flex items-center gap-1.5 cursor-pointer"
              >
                {copied ? <Check className="w-4 h-4 text-emerald-600" /> : <Copy className="w-4 h-4" />}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
              <button
                type="button"
                onClick={() => triggerDownload(activeFile.filename, activeFile.code)}
                className="min-h-[40px] px-3.5 py-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs font-medium text-slate-700 inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-4 h-4" />
                <span>Save</span>
              </button>
            </div>
          </div>

          <div className="overflow-x-auto max-h-[600px] overflow-y-auto p-3 sm:p-4 bg-white">
            <table className="w-full border-collapse font-mono text-xs leading-6">
              <tbody>
                {lines.map((line, i) => (
                  <tr key={i} className="hover:bg-slate-50">
                    <td className="w-9 pr-3 text-right select-none text-slate-400 tabular-nums align-top">
                      {i + 1}
                    </td>
                    <td className="whitespace-pre text-slate-800">{line || ' '}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
};
