import React, { useState } from 'react';
import { BarChart3, TrendingUp, TrendingDown, Minus, Info, AlertCircle, HelpCircle, ChevronDown, ChevronUp, AlertTriangle, CheckCircle2 } from 'lucide-react';
import { SimplifyResponse } from '../types/api';

interface ReadabilityCardProps {
  data: SimplifyResponse;
}

export const ReadabilityCard: React.FC<ReadabilityCardProps> = ({ data }) => {
  const [showGuide, setShowGuide] = useState(false);

  // Clamped percentage values for visual progress meters (Flesch Ease 0 to 100)
  const origFrePct = Math.min(Math.max(data.original_flesch_reading_ease, 0), 100);
  const simpFrePct = Math.min(Math.max(data.simplified_flesch_reading_ease, 0), 100);

  const freStatus = data.reading_ease_status || (data.readability_delta > 0.5 ? 'improved' : data.readability_delta < -0.5 ? 'worsened' : 'unchanged');
  const gradeStatus = data.grade_level_status || (data.fk_grade_delta < -0.3 ? 'improved' : data.fk_grade_delta > 0.3 ? 'worsened' : 'unchanged');

  return (
    <div className="bg-white rounded-2xl border border-slate-200/90 shadow-sm p-5 sm:p-6 transition-all">
      
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-4 border-b border-slate-100 gap-2">
        <div>
          <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-teal-600" />
            Readability Analysis
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Statistical readability formulas comparing syntactic and syllabic complexity.
          </p>
        </div>

        <button
          onClick={() => setShowGuide(!showGuide)}
          type="button"
          className="inline-flex items-center text-xs font-semibold text-teal-700 hover:text-teal-800 self-start sm:self-auto"
        >
          <HelpCircle className="w-3.5 h-3.5 mr-1" />
          <span>Formula Guide</span>
          {showGuide ? <ChevronUp className="w-3.5 h-3.5 ml-0.5" /> : <ChevronDown className="w-3.5 h-3.5 ml-0.5" />}
        </button>
      </div>

      {/* Explanatory Guide Box (Collapsible) */}
      {showGuide && (
        <div className="mt-4 p-4 rounded-xl bg-slate-50 border border-slate-200 text-xs text-slate-600 space-y-2.5 leading-relaxed">
          <div className="flex items-start gap-2">
            <Info className="w-4 h-4 text-teal-600 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <p className="font-semibold text-slate-800">Understanding Readability Formulas:</p>
              <ul className="list-disc list-inside space-y-1 text-slate-600">
                <li>
                  <strong className="text-slate-700">Flesch Reading Ease (0–100):</strong> A higher score indicates text that is easier to read. Standard adult reading material typically scores 60–70. Scores above 70 correspond to plain English accessible to middle schoolers. A decrease in score indicates text that is statistically more complex.
                </li>
                <li>
                  <strong className="text-slate-700">Flesch-Kincaid Grade Level:</strong> Approximates the US school grade required to comprehend the text. A lower score (e.g., Grade 6–8) is generally recommended for patient-facing healthcare communications.
                </li>
                <li>
                  <strong className="text-slate-700">Important Scientific Notice:</strong> Readability formulas are statistical estimates based solely on syllable counts and sentence lengths. They do <strong>not evaluate medical accuracy, semantic preservation, or clinical correctness</strong>. Passing or improving readability scores does not guarantee patient comprehension.
                </li>
              </ul>
            </div>
          </div>
        </div>
      )}

      {/* Prominent Readability Status Alert if Worsened */}
      {freStatus === 'worsened' && (
        <div className="mt-4 p-3.5 rounded-xl bg-rose-50/80 border border-rose-200 flex items-start space-x-3 text-xs text-rose-900">
          <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
          <div>
            <strong className="font-bold">Readability Decreased: </strong>
            <span>
              Flesch Reading Ease decreased by {Math.abs(data.readability_delta)} points (from {data.original_flesch_reading_ease} to {data.simplified_flesch_reading_ease}). 
              The generated text is statistically harder to read than the source. This is NOT reported as an improvement.
            </span>
          </div>
        </div>
      )}

      {/* Short Text Advisory Alert */}
      {data.is_short_text && (
        <div className="mt-4 p-3.5 rounded-xl bg-amber-50/80 border border-amber-200 flex items-start space-x-3 text-xs text-amber-900">
          <AlertCircle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold">Short Sample Advisory: </span>
            {data.readability_note}
          </div>
        </div>
      )}

      {/* Primary Metrics Grid */}
      <div className="mt-5 grid grid-cols-1 md:grid-cols-2 gap-5">
        
        {/* Metric 1: Flesch Reading Ease */}
        <div className="p-4 rounded-xl border border-slate-100 bg-slate-50/50 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-600">
                Flesch Reading Ease
              </span>
              
              {/* Explicit status badge: Improved, Worsened, or Approximately Unchanged */}
              <span className={`inline-flex items-center text-xs font-bold px-2 py-0.5 rounded-full ${
                freStatus === 'improved'
                  ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                  : freStatus === 'worsened'
                  ? 'bg-rose-50 text-rose-700 border border-rose-200'
                  : 'bg-slate-100 text-slate-600 border border-slate-200'
              }`}>
                {freStatus === 'improved' ? (
                  <TrendingUp className="w-3 h-3 mr-1 text-emerald-600" />
                ) : freStatus === 'worsened' ? (
                  <TrendingDown className="w-3 h-3 mr-1 text-rose-600" />
                ) : (
                  <Minus className="w-3 h-3 mr-1 text-slate-500" />
                )}
                {freStatus === 'improved' && `+${data.readability_delta} pts (Improved)`}
                {freStatus === 'worsened' && `${data.readability_delta} pts (Worsened)`}
                {freStatus === 'unchanged' && `Unchanged (${data.readability_delta > 0 ? `+${data.readability_delta}` : data.readability_delta} pts)`}
              </span>
            </div>
            
            <div className="mt-4 grid grid-cols-2 gap-4">
              <div>
                <span className="text-[11px] text-slate-400 font-medium">Original</span>
                <div className="text-2xl font-black text-slate-800 mt-0.5">
                  {data.original_flesch_reading_ease}
                </div>
              </div>
              <div>
                <span className={`text-[11px] font-medium ${
                  freStatus === 'improved' ? 'text-teal-600' : freStatus === 'worsened' ? 'text-rose-600' : 'text-slate-600'
                }`}>
                  Simplified
                </span>
                <div className={`text-2xl font-black mt-0.5 ${
                  freStatus === 'improved' ? 'text-teal-700' : freStatus === 'worsened' ? 'text-rose-700' : 'text-slate-800'
                }`}>
                  {data.simplified_flesch_reading_ease}
                </div>
              </div>
            </div>

            {/* Visual Bars */}
            <div className="mt-4 space-y-2">
              <div className="space-y-1">
                <div className="flex justify-between text-[10px] text-slate-400">
                  <span>Original Ease</span>
                  <span>{data.original_flesch_reading_ease}/100</span>
                </div>
                <div className="h-1.5 w-full bg-slate-200 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-slate-400 rounded-full transition-all duration-500"
                    style={{ width: `${origFrePct}%` }}
                  />
                </div>
              </div>
              <div className="space-y-1">
                <div className={`flex justify-between text-[10px] font-medium ${
                  freStatus === 'improved' ? 'text-teal-700' : freStatus === 'worsened' ? 'text-rose-700' : 'text-slate-600'
                }`}>
                  <span>Simplified Ease</span>
                  <span>{data.simplified_flesch_reading_ease}/100</span>
                </div>
                <div className="h-1.5 w-full bg-slate-200 rounded-full overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${
                      freStatus === 'improved' ? 'bg-teal-600' : freStatus === 'worsened' ? 'bg-rose-500' : 'bg-slate-500'
                    }`}
                    style={{ width: `${simpFrePct}%` }}
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="mt-3 pt-2 text-[11px] text-slate-500 italic flex items-center justify-between">
            <span>Higher score = easier to read (0–100 scale).</span>
            <span className="font-semibold text-slate-600">{data.reading_ease_label}</span>
          </div>
        </div>

        {/* Metric 2: Flesch-Kincaid Grade Level */}
        <div className="p-4 rounded-xl border border-slate-100 bg-slate-50/50 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-600">
                Flesch-Kincaid Grade Level
              </span>
              
              {/* Explicit status badge: Lower grade = improved */}
              <span className={`inline-flex items-center text-xs font-bold px-2 py-0.5 rounded-full ${
                gradeStatus === 'improved'
                  ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                  : gradeStatus === 'worsened'
                  ? 'bg-rose-50 text-rose-700 border border-rose-200'
                  : 'bg-slate-100 text-slate-600 border border-slate-200'
              }`}>
                {gradeStatus === 'improved' ? (
                  <TrendingDown className="w-3 h-3 mr-1 text-emerald-600" />
                ) : gradeStatus === 'worsened' ? (
                  <TrendingUp className="w-3 h-3 mr-1 text-rose-600" />
                ) : (
                  <Minus className="w-3 h-3 mr-1 text-slate-500" />
                )}
                {gradeStatus === 'improved' && `${data.fk_grade_delta} grades (Improved)`}
                {gradeStatus === 'worsened' && `+${data.fk_grade_delta} grades (Worsened)`}
                {gradeStatus === 'unchanged' && `Unchanged (${data.fk_grade_delta > 0 ? `+${data.fk_grade_delta}` : data.fk_grade_delta} grades)`}
              </span>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-4">
              <div>
                <span className="text-[11px] text-slate-400 font-medium">Original Grade</span>
                <div className="text-2xl font-black text-slate-800 mt-0.5">
                  {data.original_fk_grade}
                </div>
                <span className="text-[10px] text-slate-400">
                  {data.original_fk_grade >= 12 ? 'College level' : `Grade ${Math.round(data.original_fk_grade)}`}
                </span>
              </div>
              <div>
                <span className={`text-[11px] font-medium ${
                  gradeStatus === 'improved' ? 'text-teal-600' : gradeStatus === 'worsened' ? 'text-rose-600' : 'text-slate-600'
                }`}>
                  Simplified Grade
                </span>
                <div className={`text-2xl font-black mt-0.5 ${
                  gradeStatus === 'improved' ? 'text-teal-700' : gradeStatus === 'worsened' ? 'text-rose-700' : 'text-slate-800'
                }`}>
                  {data.simplified_fk_grade}
                </div>
                <span className="text-[10px] text-slate-500 font-medium">
                  {data.simplified_fk_grade <= 8 ? 'General public target (<= Grade 8)' : `Grade ${Math.round(data.simplified_fk_grade)}`}
                </span>
              </div>
            </div>

            {/* Qualitative summary */}
            <div className={`mt-4 p-2.5 rounded-lg border text-xs ${
              gradeStatus === 'improved'
                ? 'bg-emerald-50/50 border-emerald-200 text-emerald-800'
                : gradeStatus === 'worsened'
                ? 'bg-rose-50/50 border-rose-200 text-rose-800'
                : 'bg-white border-slate-200/70 text-slate-600'
            }`}>
              {gradeStatus === 'improved' ? (
                <span className="font-medium flex items-center gap-1.5">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                  Estimated reading level reduced by {Math.abs(data.fk_grade_delta)} grade levels.
                </span>
              ) : gradeStatus === 'unchanged' ? (
                <span className="flex items-center gap-1.5">
                  <Minus className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                  Estimated grade level approximately unchanged between versions.
                </span>
              ) : (
                <span className="font-medium flex items-center gap-1.5">
                  <AlertTriangle className="w-3.5 h-3.5 text-rose-600 shrink-0" />
                  Estimated grade level increased by {data.fk_grade_delta} grades (higher reading level required).
                </span>
              )}
            </div>
          </div>

          <div className="mt-3 pt-2 text-[11px] text-slate-500 italic flex items-center justify-between">
            <span>Lower grade level = more accessible reading level.</span>
            <span className="font-semibold text-slate-600">{data.grade_level_label}</span>
          </div>
        </div>

      </div>

      {/* Human Reference Calibration Strip (Paper Table I) */}
      <div className="mt-4 p-3 rounded-xl bg-slate-50 border border-slate-200/80 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-[11px] text-slate-600">
        <div>
          <strong className="text-slate-800">Med-EASi Human Reference Benchmark: </strong>
          <span>
            FK Ease <strong className="font-mono text-slate-800">{data.human_ref_fre ?? 45.19}</strong> | FK Grade{' '}
            <strong className="font-mono text-slate-800">{data.human_ref_fk_grade ?? 11.40}</strong>
          </span>
        </div>
        <div className="font-mono text-[11px]">
          <span className="mr-3">
            Δ Ease vs Ref:{' '}
            <strong className="text-slate-800">
              {((data.fre_distance_from_ref ?? (data.simplified_flesch_reading_ease - 45.19)) >= 0 ? '+' : '')}
              {(data.fre_distance_from_ref ?? Number((data.simplified_flesch_reading_ease - 45.19).toFixed(2)))}
            </strong>
          </span>
          <span>
            Δ Grade vs Ref:{' '}
            <strong className="text-slate-800">
              {((data.fk_distance_from_ref ?? (data.simplified_fk_grade - 11.40)) >= 0 ? '+' : '')}
              {(data.fk_distance_from_ref ?? Number((data.simplified_fk_grade - 11.40).toFixed(2)))}
            </strong>
          </span>
        </div>
      </div>

      {/* Explanatory Scientific Disclaimer */}
      <div className="mt-4 pt-3 border-t border-slate-100 flex items-start gap-2 text-[11px] text-slate-500 leading-normal">
        <Info className="w-3.5 h-3.5 text-slate-400 shrink-0 mt-0.5" />
        <span>
          <strong>Linguistic Estimates Notice:</strong> Readability formulas (Flesch Reading Ease and Flesch-Kincaid Grade Level) are statistical surface-level estimates based on syllable and sentence counts. They are <strong>not evidence of clinical correctness, medical accuracy, or patient comprehension</strong>.
        </span>
      </div>

    </div>
  );
};
