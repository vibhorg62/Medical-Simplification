import React, { useState } from 'react';
import { Copy, Check, Sparkles, BookOpen, Info, AlertTriangle } from 'lucide-react';
import { SimplifyResponse } from '../types/api';

interface ResultsComparisonProps {
  data: SimplifyResponse;
}

export const ResultsComparison: React.FC<ResultsComparisonProps> = ({ data }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(data.simplified_text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (e) {
      console.error('Failed to copy text', e);
    }
  };

  const wordDelta = data.simplified_word_count - data.original_word_count;
  const isIdentical = data.original_text.trim() === data.simplified_text.trim();
  const hasWarnings = data.safety_checks?.has_warnings ?? false;
  const copySim = data.safety_checks?.copy_similarity;
  const copyPct = copySim !== undefined ? Math.round(copySim * 100) : null;
  const freStatus = data.reading_ease_status || (data.readability_delta > 0.5 ? 'improved' : data.readability_delta < -0.5 ? 'worsened' : 'unchanged');

  // Collect warning messages from itemized safety checks
  const warningItems = (data.safety_checks?.checks || []).filter(c => c.status === 'warning' || c.status === 'error');

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
          <BookOpen className="w-4 h-4 text-teal-600" />
          Text Comparison
        </h2>
        <span className="text-xs text-slate-500 font-medium">
          Side-by-side linguistic comparison
        </span>
      </div>

      {/* Notice if text was already in plain English */}
      {isIdentical && (
        <div className="p-3.5 rounded-xl bg-sky-50 border border-sky-200 text-xs text-sky-900 flex items-start space-x-2.5">
          <Info className="w-4 h-4 text-sky-600 shrink-0 mt-0.5" />
          <div>
            <strong className="font-semibold">Notice — Input text is already accessible plain language: </strong>
            This sentence has a high readability score (Flesch Ease: {data.original_flesch_reading_ease}/100, Grade {data.original_fk_grade}). 
            Because it already uses everyday non-clinical terms rather than technical clinical jargon, the system preserved the text.
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        
        {/* Original Text Card */}
        <div className="bg-white rounded-2xl border border-slate-200/90 shadow-sm p-5 sm:p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between pb-3 border-b border-slate-100">
              <div className="flex items-center space-x-2">
                <span className="w-2.5 h-2.5 rounded-full bg-slate-400"></span>
                <h3 className="text-sm font-bold text-slate-800 uppercase tracking-wider">
                  Original Medical Text
                </h3>
              </div>
              <div className="flex items-center space-x-2 text-xs">
                <span className="bg-slate-100 text-slate-600 px-2.5 py-0.5 rounded-md font-medium">
                  {data.original_word_count} words
                </span>
                <span className="bg-slate-100 text-slate-700 px-2.5 py-0.5 rounded-md font-mono text-[11px]">
                  Grade {data.original_fk_grade}
                </span>
              </div>
            </div>

            <div className="mt-4 p-4 rounded-xl bg-slate-50/70 border border-slate-100">
              <p className="text-sm text-slate-800 leading-relaxed font-normal whitespace-pre-wrap">
                {data.original_text}
              </p>
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-100 flex items-center justify-between text-xs text-slate-500">
            <span>Flesch Ease: <strong className="text-slate-700">{data.original_flesch_reading_ease}</strong> / 100</span>
            <span className="italic">Source clinical phrasing</span>
          </div>
        </div>

        {/* Simplified Output Card */}
        <div className={`bg-white rounded-2xl border shadow-sm p-5 sm:p-6 flex flex-col justify-between transition-all ${
          hasWarnings
            ? 'border-amber-300 ring-1 ring-amber-400/30'
            : freStatus === 'worsened'
            ? 'border-rose-200 ring-1 ring-rose-300/20'
            : 'border-teal-200/90 ring-1 ring-teal-500/10'
        }`}>
          <div>
            <div className="flex items-center justify-between pb-3 border-b border-slate-100">
              <div className="flex items-center space-x-2">
                <span className={`w-2.5 h-2.5 rounded-full ${
                  hasWarnings ? 'bg-amber-500' : 'bg-teal-500 animate-pulse'
                }`}></span>
                <h3 className="text-sm font-bold text-slate-800 uppercase tracking-wider flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-teal-600" />
                  Generated Output
                </h3>
              </div>
              
              <div className="flex items-center space-x-2">
                <span className="bg-slate-100 text-slate-700 border border-slate-200 px-2.5 py-0.5 rounded-md text-xs font-medium">
                  {data.simplified_word_count} words
                  {wordDelta !== 0 && (
                    <span className="text-[11px] ml-1 text-slate-400">
                      ({wordDelta > 0 ? `+${wordDelta}` : wordDelta})
                    </span>
                  )}
                </span>

                <button
                  id="copy-simplified-btn"
                  onClick={handleCopy}
                  type="button"
                  className={`inline-flex items-center space-x-1 px-2.5 py-1 rounded-md text-xs font-medium transition ${
                    copied
                      ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                      : 'bg-slate-100 text-slate-700 hover:bg-teal-50 hover:text-teal-800'
                  }`}
                  title="Copy generated text to clipboard"
                >
                  {copied ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-600" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5 text-slate-500" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* HIGH-VISIBILITY WARNING BANNER DIRECTLY ABOVE GENERATED OUTPUT */}
            {hasWarnings && (
              <div className="mt-4 p-3.5 rounded-xl bg-amber-50 border border-amber-300 text-amber-900 text-xs space-y-2 shadow-xs">
                <div className="flex items-start gap-2">
                  <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                  <div className="space-y-1 w-full">
                    <div className="flex items-center justify-between">
                      <strong className="font-bold text-amber-900 text-xs">
                        Clinical Review Recommended — Potential Discrepancy Detected
                      </strong>
                      <span className="text-[10px] font-bold uppercase tracking-wider bg-amber-200/80 text-amber-800 px-1.5 py-0.5 rounded">
                        Action Required
                      </span>
                    </div>
                    <p className="text-[11px] text-amber-800 leading-normal">
                      The automated safeguard checks detected differences that may alter clinical meaning:
                    </p>
                    <ul className="list-disc list-inside space-y-0.5 text-[11px] text-amber-900 font-medium pl-1">
                      {warningItems.map((w, idx) => (
                        <li key={idx}>
                          <span className="font-semibold">{w.name}: </span>
                          <span>{w.details || w.message}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
                <div className="pt-2 border-t border-amber-200/80 text-[10px] text-amber-800 italic">
                  Passing automated checks does not guarantee medical accuracy. Clinical judgment is always required.
                </div>
              </div>
            )}

            {/* Generated Output Text */}
            <div className={`mt-4 p-4 rounded-xl border ${
              hasWarnings
                ? 'bg-amber-50/20 border-amber-200/80'
                : 'bg-teal-50/30 border-teal-100/70'
            }`}>
              <p className="text-sm text-slate-900 leading-relaxed font-medium whitespace-pre-wrap">
                {data.simplified_text}
              </p>
            </div>
          </div>

          {/* Qualified Output Footer */}
          <div className="mt-4 pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
            <div className="flex items-center gap-2 flex-wrap">
              <span>
                Flesch Ease: <strong className={freStatus === 'improved' ? 'text-teal-700' : freStatus === 'worsened' ? 'text-rose-700' : 'text-slate-700'}>
                  {data.simplified_flesch_reading_ease}
                </strong> / 100
              </span>
              {copyPct !== null && (
                <span
                  title="Normalized sequence similarity between source and generated output (detects conservative copying)"
                  className={`px-2 py-0.5 rounded text-[11px] font-medium border ${
                    copyPct >= 85
                      ? 'bg-sky-50 text-sky-800 border-sky-200'
                      : 'bg-slate-50 text-slate-600 border-slate-200'
                  }`}
                >
                  {copyPct}% source match{copyPct >= 85 ? ' (minimal edits)' : ''}
                </span>
              )}
              {data.use_lexicon_postprocess === false && (
                <span className="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-slate-100 text-slate-600 border border-slate-200">
                  Raw Output
                </span>
              )}
            </div>
            
            {/* Qualified labeling instead of unconditional 'Plain-language output' */}
            <span className={`font-medium px-2 py-0.5 rounded text-[11px] ${
              hasWarnings
                ? 'bg-amber-100 text-amber-800 border border-amber-200'
                : freStatus === 'worsened'
                ? 'bg-rose-100 text-rose-800 border border-rose-200'
                : freStatus === 'improved'
                ? 'bg-teal-50 text-teal-700 border border-teal-200'
                : 'bg-slate-100 text-slate-600 border border-slate-200'
            }`}>
              {hasWarnings
                ? 'Model Output (Review Recommended)'
                : freStatus === 'worsened'
                ? 'Model Output (Readability Decreased)'
                : freStatus === 'improved'
                ? 'Model Output (Readability Improved)'
                : 'Model Output (Similar Readability)'}
            </span>
          </div>
        </div>

      </div>
    </div>
  );
};
