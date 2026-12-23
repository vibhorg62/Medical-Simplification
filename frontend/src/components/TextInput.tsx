import React from 'react';
import { Sparkles, Trash2, ArrowRight, Lightbulb } from 'lucide-react';

interface TextInputProps {
  text: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onClear: () => void;
  isLoading: boolean;
  maxChars?: number;
}

const SAMPLE_TEXTS = [
  {
    title: 'Lab & Unit Preservation (14,800/µL)',
    text: 'The patient was afebrile and hemodynamically stable, with a leukocyte count of 14,800/µL and a lactate concentration of 2.1 mmol/L; blood cultures remained pending at the time of documentation.',
  },
  {
    title: 'Hypertension Regimen',
    text: 'The patient was administered 50mg of hydrochlorothiazide daily to alleviate symptoms associated with severe arterial hypertension.',
  },
  {
    title: 'Negation / Infarction',
    text: 'Electrocardiogram demonstrated sinus rhythm with no evidence of acute myocardial infarction or ischemic ST-segment changes.',
  },
  {
    title: 'Pediatric Antibiotic Dosage',
    text: 'Patient was prescribed amoxicillin clavulanate 250mg/5ml suspension, 10ml orally twice daily for 10 days for acute otitis media.',
  },
  {
    title: 'Symptom Presentation',
    text: 'The patient presents with severe dyspnea, peripheral edema in bilateral lower extremities, and reports orthopnea consistent with congestive heart failure.',
  },
];

export const TextInput: React.FC<TextInputProps> = ({
  text,
  onChange,
  onSubmit,
  onClear,
  isLoading,
  maxChars = 1000,
}) => {
  const charCount = text.length;
  const isOverLimit = charCount > maxChars;
  const isEmpty = text.trim().length === 0;

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      if (!isEmpty && !isOverLimit && !isLoading) {
        onSubmit();
      }
    }
  };

  return (
    <div className="bg-white rounded-2xl border border-slate-200/90 shadow-sm p-5 sm:p-6 transition-all hover:border-slate-300">
      
      {/* Header and Actions */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3 border-b border-slate-100 gap-2">
        <div>
          <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
            Enter Medical Text
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Paste a complex clinical sentence, discharge summary, or report excerpt to simplify.
          </p>
        </div>

        <div className="flex items-center space-x-2 self-end sm:self-auto">
          {text && (
            <button
              onClick={onClear}
              type="button"
              disabled={isLoading}
              className="inline-flex items-center px-2.5 py-1 text-xs font-medium text-slate-600 hover:text-rose-600 hover:bg-rose-50 rounded-md transition"
              title="Clear input"
            >
              <Trash2 className="w-3.5 h-3.5 mr-1" />
              Clear
            </button>
          )}
        </div>
      </div>

      {/* Textarea */}
      <div className="mt-3 relative">
        <textarea
          id="medical-input"
          value={text}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="e.g. The patient was administered 20mg of furosemide intravenously to alleviate pulmonary congestion..."
          rows={5}
          disabled={isLoading}
          className={`w-full rounded-xl border p-4 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 transition resize-y leading-relaxed ${
            isOverLimit
              ? 'border-rose-400 focus:ring-rose-200 focus:border-rose-500 bg-rose-50/20'
              : 'border-slate-200 focus:ring-teal-200 focus:border-teal-500 bg-slate-50/40 focus:bg-white'
          }`}
        />

        {/* Character Counter */}
        <div className="flex items-center justify-between mt-2 text-xs">
          <div className="text-slate-400">
            Tip: Press <kbd className="px-1.5 py-0.5 bg-slate-100 border border-slate-300 rounded text-slate-600 text-[10px] font-mono">Ctrl</kbd> + <kbd className="px-1.5 py-0.5 bg-slate-100 border border-slate-300 rounded text-slate-600 text-[10px] font-mono">Enter</kbd> to run
          </div>
          <div className={`font-mono font-medium ${isOverLimit ? 'text-rose-600 font-bold' : 'text-slate-400'}`}>
            {charCount} / {maxChars} characters
          </div>
        </div>
      </div>

      {/* Quick Test Samples */}
      <div className="mt-4 pt-3 border-t border-slate-100">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-600 mb-2">
          <Lightbulb className="w-3.5 h-3.5 text-amber-500" />
          <span>Quick test examples (click to load):</span>
        </div>
        <div className="flex flex-wrap gap-2">
          {SAMPLE_TEXTS.map((sample, idx) => (
            <button
              key={idx}
              type="button"
              disabled={isLoading}
              onClick={() => onChange(sample.text)}
              className="text-xs bg-slate-100/90 hover:bg-teal-50 hover:text-teal-800 hover:border-teal-300 text-slate-700 px-3 py-1.5 rounded-lg border border-slate-200/80 transition text-left"
            >
              {sample.title}
            </button>
          ))}
        </div>
      </div>

      {/* Submit Button */}
      <div className="mt-5 flex justify-end">
        <button
          id="simplify-button"
          onClick={onSubmit}
          type="button"
          disabled={isEmpty || isOverLimit || isLoading}
          className={`inline-flex items-center justify-center px-6 py-2.5 rounded-xl font-semibold text-sm shadow-sm transition-all ${
            isEmpty || isOverLimit || isLoading
              ? 'bg-slate-200 text-slate-400 cursor-not-allowed'
              : 'bg-teal-600 hover:bg-teal-700 text-white shadow-teal-600/20 hover:shadow-md'
          }`}
        >
          {isLoading ? (
            <>
              <svg className="animate-spin -ml-1 mr-2.5 h-4 w-4 text-white" fill="none" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
              </svg>
              <span>Generating Simplification...</span>
            </>
          ) : (
            <>
              <Sparkles className="w-4 h-4 mr-2" />
              <span>Simplify Text</span>
              <ArrowRight className="w-4 h-4 ml-1.5 opacity-70" />
            </>
          )}
        </button>
      </div>

    </div>
  );
};
