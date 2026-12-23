import React from 'react';
import { ShieldCheck, AlertTriangle, AlertOctagon, CheckCircle2, Info } from 'lucide-react';
import { SafetyCheckResult } from '../types/api';

interface SafetyCheckCardProps {
  safety: SafetyCheckResult;
}

export const SafetyCheckCard: React.FC<SafetyCheckCardProps> = ({ safety }) => {
  const isWarning = safety.has_warnings;
  const isError = safety.overall_status.includes('Unable');

  return (
    <div className="bg-white rounded-2xl border border-slate-200/90 shadow-sm p-5 sm:p-6 transition-all">
      
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-4 border-b border-slate-100 gap-2">
        <div>
          <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-teal-600" />
            Meaning Preservation & Safety Checks
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Transparent rule-based heuristic checks comparing clinical facts, numbers, and polarity.
          </p>
        </div>

        <span className="text-[11px] font-medium text-slate-400 bg-slate-100 px-2 py-0.5 rounded">
          Heuristic Evaluator
        </span>
      </div>

      {/* Overall Status Banner */}
      <div className={`mt-4 p-4 rounded-xl border flex items-start space-x-3 transition-all ${
        isError
          ? 'bg-rose-50 border-rose-200 text-rose-900'
          : isWarning
          ? 'bg-amber-50 border-amber-200 text-amber-900'
          : 'bg-emerald-50/80 border-emerald-200 text-emerald-900'
      }`}>
        <div className="shrink-0 mt-0.5">
          {isError ? (
            <AlertOctagon className="w-5 h-5 text-rose-600" />
          ) : isWarning ? (
            <AlertTriangle className="w-5 h-5 text-amber-600" />
          ) : (
            <CheckCircle2 className="w-5 h-5 text-emerald-600" />
          )}
        </div>
        <div className="space-y-1">
          <div className="text-sm font-bold">
            {safety.overall_status}
          </div>
          <div className="text-xs opacity-90 leading-relaxed">
            {safety.disclaimer}
          </div>
        </div>
      </div>

      {/* Itemized Heuristic Checks */}
      <div className="mt-5 space-y-3">
        <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600">
          Check Details by Category
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {safety.checks.map((check, idx) => {
            const isPassed = check.status === 'passed';
            const isWarn = check.status === 'warning';
            const isErr = check.status === 'error';

            return (
              <div
                key={idx}
                className={`p-3.5 rounded-xl border transition flex flex-col justify-between ${
                  isWarn
                    ? 'border-amber-300 bg-amber-50/40 ring-1 ring-amber-400/20'
                    : isErr
                    ? 'border-rose-300 bg-rose-50/40'
                    : 'border-slate-200/80 bg-slate-50/30'
                }`}
              >
                <div>
                  <div className="flex items-center justify-between pb-1.5 border-b border-slate-100">
                    <span className="text-xs font-bold text-slate-800">
                      {check.name}
                    </span>
                    
                    <span className={`inline-flex items-center px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider ${
                      isPassed
                        ? 'bg-emerald-100 text-emerald-800'
                        : isWarn
                        ? 'bg-amber-100 text-amber-800 animate-pulse'
                        : isErr
                        ? 'bg-rose-100 text-rose-800'
                        : 'bg-blue-100 text-blue-800'
                    }`}>
                      {check.status}
                    </span>
                  </div>

                  <p className="mt-2 text-xs font-medium text-slate-800">
                    {check.message}
                  </p>
                  
                  {check.details && (
                    <p className="mt-1 text-[11px] text-slate-600 leading-normal">
                      {check.details}
                    </p>
                  )}
                </div>

                {/* Detected chips if present */}
                {(check.original_found.length > 0 || check.simplified_found.length > 0) && (
                  <div className="mt-2.5 pt-2 border-t border-slate-100 text-[10px] space-y-1">
                    {check.original_found.length > 0 && (
                      <div className="flex items-center gap-1 flex-wrap">
                        <span className="text-slate-400">Source:</span>
                        {check.original_found.map((item, i) => (
                          <span key={i} className="bg-slate-200/70 text-slate-700 px-1.5 py-0.5 rounded font-mono">
                            {item}
                          </span>
                        ))}
                      </div>
                    )}
                    {check.simplified_found.length > 0 && (
                      <div className="flex items-center gap-1 flex-wrap">
                        <span className="text-teal-600">Output:</span>
                        {check.simplified_found.map((item, i) => (
                          <span key={i} className="bg-teal-50 text-teal-800 border border-teal-200 px-1.5 py-0.5 rounded font-mono">
                            {item}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}

              </div>
            );
          })}
        </div>
      </div>

      {/* Safety Notice Footer */}
      <div className="mt-4 pt-3 border-t border-slate-100 text-[11px] text-slate-500 flex items-center gap-1.5">
        <Info className="w-3.5 h-3.5 text-slate-400 shrink-0" />
        <span>
          Passing heuristic checks does not guarantee clinical equivalence or safety. Always verify clinical information with a certified healthcare professional.
        </span>
      </div>

    </div>
  );
};
