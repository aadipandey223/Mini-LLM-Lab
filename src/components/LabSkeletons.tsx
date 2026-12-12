import React, { useCallback, useEffect, useRef, useState } from 'react';

/**
 * Triggers a smooth, bounded skeleton transition window during discrete
 * recalculations (model scale swaps, stage changes, tensor simulations, or
 * PyTorch code regeneration) while automatically canceling stale timers.
 */
export function useComputeSkeleton(durationMs = 260) {
  const [isComputing, setIsComputing] = useState(false);
  const timerRef = useRef<number | null>(null);

  const triggerCompute = useCallback(
    (customDuration?: number) => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
      setIsComputing(true);
      timerRef.current = window.setTimeout(() => {
        setIsComputing(false);
        timerRef.current = null;
      }, customDuration ?? durationMs);
    },
    [durationMs]
  );

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  return { isComputing, triggerCompute };
}

export const SkeletonBlock: React.FC<{ className?: string }> = ({ className = '' }) => (
  <div className={`lab-skeleton rounded-md ${className}`} aria-hidden="true" />
);

export const ArchitectureStageSkeleton: React.FC<{ variant: 'gqa' | 'rope' | 'kv-speed' }> = ({
  variant,
}) => {
  return (
    <section
      role="status"
      aria-busy="true"
      aria-label="Calculating tensor architecture simulation"
      className="bg-lab-surface border border-lab-border rounded-xl p-5 sm:p-7 space-y-6"
    >
      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
        <div className="space-y-2.5 flex-1 max-w-2xl">
          <SkeletonBlock className="h-6 w-64 max-w-full" />
          <SkeletonBlock className="h-4 w-full" />
          <SkeletonBlock className="h-4 w-4/5" />
        </div>
        <div className="flex gap-2 shrink-0">
          <SkeletonBlock className="h-10 w-16 rounded-lg" />
          <SkeletonBlock className="h-10 w-16 rounded-lg" />
          <SkeletonBlock className="h-10 w-16 rounded-lg" />
        </div>
      </div>

      {variant === 'gqa' && (
        <>
          <div className="rounded-xl border border-lab-border/80 bg-lab-panel/50 p-6 space-y-8">
            <div className="flex justify-center gap-4">
              {Array.from({ length: 6 }).map((_, i) => (
                <SkeletonBlock key={i} className="h-8 w-12 rounded-md" />
              ))}
            </div>
            <div className="flex justify-center gap-16">
              <SkeletonBlock className="h-9 w-24 rounded-lg" />
              <SkeletonBlock className="h-9 w-24 rounded-lg" />
            </div>
          </div>

          <div className="pt-4 border-t border-lab-border grid grid-cols-1 md:grid-cols-2 gap-8 items-center">
            <div className="space-y-2.5">
              <SkeletonBlock className="h-4 w-48" />
              <SkeletonBlock className="h-4 w-full" />
              <SkeletonBlock className="h-4 w-5/6" />
              <SkeletonBlock className="h-5 w-56" />
            </div>
            <div className="space-y-3.5">
              {[95, 42, 22].map((w, i) => (
                <div key={i} className="space-y-1.5">
                  <div className="flex justify-between">
                    <SkeletonBlock className="h-3.5 w-36" />
                    <SkeletonBlock className="h-3.5 w-16" />
                  </div>
                  <div className="h-2 bg-lab-track rounded-full overflow-hidden">
                    <div
                      className="lab-skeleton h-full rounded-full"
                      style={{ width: `${w}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </>
      )}

      {variant === 'rope' && (
        <div className="grid grid-cols-1 md:grid-cols-12 gap-8 items-center">
          <div className="md:col-span-5 flex flex-col items-center justify-center rounded-xl border border-lab-border/80 bg-lab-panel/50 p-6 space-y-4">
            <SkeletonBlock className="w-52 h-52 sm:w-56 sm:h-56 rounded-full" />
            <SkeletonBlock className="h-3.5 w-36" />
          </div>
          <div className="md:col-span-7 space-y-5">
            {Array.from({ length: 3 }).map((_, i) => (
              <div key={i} className="space-y-2">
                <div className="flex justify-between">
                  <SkeletonBlock className="h-4 w-44" />
                  <SkeletonBlock className="h-4 w-16" />
                </div>
                <SkeletonBlock className="h-2.5 w-full rounded-full" />
              </div>
            ))}
            <div className="pt-4 border-t border-lab-border space-y-2.5">
              <SkeletonBlock className="h-4 w-full" />
              <SkeletonBlock className="h-4 w-full" />
              <SkeletonBlock className="h-4 w-5/6" />
            </div>
          </div>
        </div>
      )}

      {variant === 'kv-speed' && (
        <div className="space-y-5">
          <div className="rounded-xl border border-lab-border/80 bg-lab-panel/50 p-5 space-y-4">
            <SkeletonBlock className="h-48 w-full rounded-lg" />
            <div className="flex justify-center gap-6">
              <SkeletonBlock className="h-3.5 w-44" />
              <SkeletonBlock className="h-3.5 w-40" />
            </div>
          </div>
          <div className="space-y-2">
            <div className="flex justify-between">
              <SkeletonBlock className="h-3.5 w-44" />
              <SkeletonBlock className="h-3.5 w-24" />
            </div>
            <SkeletonBlock className="h-2.5 w-full rounded-full" />
          </div>
          <div className="pt-4 border-t border-lab-border grid grid-cols-2 sm:grid-cols-4 gap-4">
            {Array.from({ length: 4 }).map((_, i) => (
              <div key={i} className="space-y-2">
                <SkeletonBlock className="h-3.5 w-24" />
                <SkeletonBlock className="h-6 w-20" />
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
};

export const TrainingStageSkeleton: React.FC<{ variant: 'pretrain' | 'sft' | 'dpo' }> = ({
  variant,
}) => {
  return (
    <section
      role="status"
      aria-busy="true"
      aria-label="Calculating training and alignment simulation"
      className="bg-lab-surface border border-lab-border rounded-xl p-5 sm:p-7 space-y-6"
    >
      <div className="space-y-2.5 max-w-2xl">
        <SkeletonBlock className="h-6 w-72 max-w-full" />
        <SkeletonBlock className="h-4 w-full" />
        <SkeletonBlock className="h-4 w-4/5" />
      </div>

      {variant === 'pretrain' && (
        <>
          <div className="rounded-xl border border-lab-border/80 bg-lab-panel/50 p-5 space-y-3">
            <SkeletonBlock className="h-52 w-full rounded-lg" />
            <div className="flex justify-center gap-6">
              <SkeletonBlock className="h-3.5 w-28" />
              <SkeletonBlock className="h-3.5 w-40" />
            </div>
          </div>
          <div className="pt-3 border-t border-lab-border grid grid-cols-2 sm:grid-cols-4 gap-4">
            {Array.from({ length: 4 }).map((_, i) => (
              <div key={i} className="space-y-2">
                <SkeletonBlock className="h-3.5 w-24" />
                <SkeletonBlock className="h-6 w-16" />
              </div>
            ))}
          </div>
          <div className="pt-4 border-t border-lab-border grid grid-cols-1 md:grid-cols-2 gap-6">
            {Array.from({ length: 4 }).map((_, i) => (
              <div key={i} className="space-y-2">
                <div className="flex justify-between">
                  <SkeletonBlock className="h-4 w-36" />
                  <SkeletonBlock className="h-4 w-16" />
                </div>
                <SkeletonBlock className="h-2.5 w-full rounded-full" />
              </div>
            ))}
          </div>
        </>
      )}

      {variant === 'sft' && (
        <>
          <div className="flex flex-wrap gap-2">
            <SkeletonBlock className="h-9 w-44 rounded-lg" />
            <SkeletonBlock className="h-9 w-44 rounded-lg" />
          </div>
          <div className="rounded-xl border border-lab-border/80 bg-lab-panel/50 p-5 flex flex-wrap gap-2">
            {[64, 48, 84, 52, 92, 44, 72, 60, 88, 56, 76, 48, 96, 62, 54, 80, 68, 52].map(
              (w, i) => (
                <div
                  key={i}
                  className="lab-skeleton h-7 rounded-[5px]"
                  style={{ width: `${w}px` }}
                />
              )
            )}
          </div>
          <div className="pt-4 border-t border-lab-border flex flex-col sm:flex-row justify-between gap-4">
            <SkeletonBlock className="h-4 w-80 max-w-full" />
            <SkeletonBlock className="h-8 w-72 max-w-full rounded-lg" />
          </div>
        </>
      )}

      {variant === 'dpo' && (
        <>
          <SkeletonBlock className="h-14 w-full rounded-lg" />
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="border border-lab-border rounded-xl p-4 space-y-2.5">
              <div className="flex justify-between">
                <SkeletonBlock className="h-4 w-36" />
                <SkeletonBlock className="h-4 w-14" />
              </div>
              <SkeletonBlock className="h-28 w-full" />
              <SkeletonBlock className="h-3.5 w-4/5" />
            </div>
            <div className="border border-lab-border rounded-xl p-4 space-y-2.5">
              <div className="flex justify-between">
                <SkeletonBlock className="h-4 w-36" />
                <SkeletonBlock className="h-4 w-14" />
              </div>
              <SkeletonBlock className="h-28 w-full" />
              <SkeletonBlock className="h-3.5 w-4/5" />
            </div>
          </div>
          <div className="pt-4 border-t border-lab-border grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 space-y-4">
              {Array.from({ length: 3 }).map((_, i) => (
                <div key={i} className="space-y-2">
                  <SkeletonBlock className="h-4 w-48" />
                  <SkeletonBlock className="h-2.5 w-full rounded-full" />
                </div>
              ))}
            </div>
            <div className="lg:col-span-5 space-y-2.5">
              {Array.from({ length: 5 }).map((_, i) => (
                <SkeletonBlock key={i} className="h-4 w-full" />
              ))}
            </div>
          </div>
        </>
      )}
    </section>
  );
};

export const BpeTokensSkeleton: React.FC = () => (
  <div
    role="status"
    aria-busy="true"
    aria-label="Computing BPE token merges"
    className="rounded-xl border border-lab-border/80 bg-lab-panel/60 p-4 sm:p-5 flex flex-wrap gap-1.5"
  >
    {[42, 68, 34, 54, 76, 38, 62, 48, 84, 32, 58, 44, 72, 36, 64, 52, 46, 80, 38, 56, 48, 66].map(
      (w, idx) => (
        <div
          key={idx}
          className="lab-skeleton h-6 rounded-[5px]"
          style={{ width: `${w}px` }}
        />
      )
    )}
  </div>
);

export const PyTorchCodeSkeleton: React.FC = () => {
  const widths = [42, 68, 56, 28, 74, 62, 48, 82, 58, 66, 36, 78, 64, 50, 72, 44];
  return (
    <div
      role="status"
      aria-busy="true"
      aria-label="Generating synced PyTorch implementation"
      className="p-4 sm:p-5 space-y-2.5 bg-lab-surface"
    >
      {widths.map((w, idx) => (
        <div key={idx} className="flex items-center gap-4">
          <SkeletonBlock className="h-4 w-6 shrink-0" />
          <div className="lab-skeleton h-4 rounded" style={{ width: `${w}%` }} />
        </div>
      ))}
    </div>
  );
};
