import React, { useState } from 'react';
import { FlaskConical, ChevronDown, ChevronUp, Info, AlertCircle } from 'lucide-react';

interface BenchmarkRow {
  model: string;
  stage: string;
  sari: string;
  rouge1: string;
  rougeL: string;
  fkGrade: string;
  fkEase: string;
  highlight?: 'ref' | 'best-cal' | 'default';
}

const PAPER_TABLE_I: BenchmarkRow[] = [
  { model: 'Human Reference', stage: 'Gold Target', sari: '99.39', rouge1: '100.00', rougeL: '100.00', fkGrade: '11.40', fkEase: '45.19', highlight: 'ref' },
  { model: 'Qwen-2.5-3B-Instruct', stage: 'Zero-Shot', sari: '38.12', rouge1: '27.57', rougeL: '22.47', fkGrade: '9.15', fkEase: '57.93' },
  { model: 'Qwen-2.5-3B-Instruct', stage: 'Fine-Tuned (QLoRA)', sari: '45.30 (+7.18)', rouge1: '46.01 (+18.44)', rougeL: '42.35 (+19.88)', fkGrade: '11.57 (+2.42)', fkEase: '44.79 (-13.14)', highlight: 'best-cal' },
  { model: 'FLAN-T5-XL (3B)', stage: 'Zero-Shot', sari: '42.96', rouge1: '46.23', rougeL: '42.42', fkGrade: '12.70', fkEase: '34.43' },
  { model: 'FLAN-T5-XL (3B)', stage: 'Fine-Tuned (QLoRA)', sari: '45.95 (+2.99)', rouge1: '48.96 (+2.73)', rougeL: '45.18 (+2.76)', fkGrade: '13.12 (+0.42)', fkEase: '32.49 (-1.94)' },
  { model: 'BART-large (406M)', stage: 'Zero-Shot', sari: '47.38', rouge1: '48.40', rougeL: '44.40', fkGrade: '13.60', fkEase: '30.27' },
  { model: 'BART-large (406M)', stage: 'Fine-Tuned (Full)', sari: '46.55 (-0.83)', rouge1: '48.41 (+0.01)', rougeL: '44.50 (+0.10)', fkGrade: '13.31 (-0.29)', fkEase: '31.37 (+1.10)' },
];

export const PaperBenchmarkCard: React.FC = () => {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="bg-white rounded-2xl border border-slate-200/90 shadow-sm p-5 sm:p-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
            <FlaskConical className="w-4 h-4 text-teal-600" />
            Reported Paper Benchmarks (Med-EASi Test Set)
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Reference results from our T4 GPU comparative study (Table I). Live inference above always uses the actual connected model shown in the header badge.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setExpanded(!expanded)}
          className="inline-flex items-center text-xs font-semibold text-teal-700 hover:text-teal-800 bg-teal-50 hover:bg-teal-100 border border-teal-200 px-3 py-1.5 rounded-lg transition self-start sm:self-auto"
        >
          <span>{expanded ? 'Hide Paper Table' : 'View Paper Table & Error Audit'}</span>
          {expanded ? <ChevronUp className="w-3.5 h-3.5 ml-1" /> : <ChevronDown className="w-3.5 h-3.5 ml-1" />}
        </button>
      </div>

      {expanded && (
        <div className="mt-5 space-y-4">
          <div className="overflow-x-auto rounded-xl border border-slate-200">
            <table className="min-w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 uppercase tracking-wider text-[10px]">
                <tr>
                  <th className="py-2.5 px-3 font-bold">Model / Reference</th>
                  <th className="py-2.5 px-3 font-bold">Stage</th>
                  <th className="py-2.5 px-3 font-bold text-right">SARI (↑)</th>
                  <th className="py-2.5 px-3 font-bold text-right">ROUGE-1 (↑)</th>
                  <th className="py-2.5 px-3 font-bold text-right">ROUGE-L (↑)</th>
                  <th className="py-2.5 px-3 font-bold text-right">FK Grade (↓)</th>
                  <th className="py-2.5 px-3 font-bold text-right">FK Ease (↑)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {PAPER_TABLE_I.map((row, idx) => (
                  <tr
                    key={idx}
                    className={
                      row.highlight === 'ref'
                        ? 'bg-slate-50/90 font-semibold text-slate-900'
                        : row.highlight === 'best-cal'
                        ? 'bg-teal-50/70 font-semibold text-teal-950'
                        : 'text-slate-700 hover:bg-slate-50/50'
                    }
                  >
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      {row.model}
                      {row.highlight === 'best-cal' && (
                        <span className="ml-2 text-[10px] font-bold bg-teal-600 text-white px-1.5 py-0.5 rounded">
                          Best Calibrated
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">{row.stage}</td>
                    <td className="py-2.5 px-3 text-right font-mono">{row.sari}</td>
                    <td className="py-2.5 px-3 text-right font-mono">{row.rouge1}</td>
                    <td className="py-2.5 px-3 text-right font-mono">{row.rougeL}</td>
                    <td className="py-2.5 px-3 text-right font-mono">{row.fkGrade}</td>
                    <td className="py-2.5 px-3 text-right font-mono">{row.fkEase}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <div className="p-3.5 rounded-xl bg-teal-50/50 border border-teal-200/80 space-y-1">
              <div className="font-bold text-teal-900 flex items-center gap-1.5">
                <Info className="w-3.5 h-3.5 text-teal-600" />
                Readability Calibration
              </div>
              <p className="text-[11px] text-teal-900/85 leading-relaxed">
                Fine-tuned <strong>Qwen-2.5-3B-Instruct</strong> matched the human reference distribution closest (FK Grade <strong>11.57</strong> vs <strong>11.40</strong>; FK Ease <strong>44.79</strong> vs <strong>45.19</strong>).
              </p>
            </div>
            <div className="p-3.5 rounded-xl bg-amber-50/50 border border-amber-200/80 space-y-1">
              <div className="font-bold text-amber-900 flex items-center gap-1.5">
                <AlertCircle className="w-3.5 h-3.5 text-amber-600" />
                Conservative Copying
              </div>
              <p className="text-[11px] text-amber-900/85 leading-relaxed">
                <strong>FLAN-T5-XL</strong> &amp; <strong>BART-large</strong> retained high SARI/ROUGE via near-verbatim copying (FK Grade <strong>13.12–13.31</strong>). This prototype flags high source similarity directly on outputs.
              </p>
            </div>
            <div className="p-3.5 rounded-xl bg-rose-50/50 border border-rose-200/80 space-y-1">
              <div className="font-bold text-rose-900 flex items-center gap-1.5">
                <AlertCircle className="w-3.5 h-3.5 text-rose-600" />
                Qualitative Error Modes (Table II)
              </div>
              <p className="text-[11px] text-rose-900/85 leading-relaxed">
                Even calibrated LLMs can exhibit <strong>factual omission</strong> (dropping prognostic clauses) or <strong>unsupported addition</strong> (e.g. adding &ldquo;enlarged prostate&rdquo; when not stated). Always verify clinically.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
