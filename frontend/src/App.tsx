import React, { useState, useEffect } from 'react';
import { Header } from './components/Header';
import { TextInput } from './components/TextInput';
import { ResultsComparison } from './components/ResultsComparison';
import { ReadabilityCard } from './components/ReadabilityCard';
import { SafetyCheckCard } from './components/SafetyCheckCard';
import { DisclaimerBanner } from './components/DisclaimerBanner';
import { PaperBenchmarkCard } from './components/PaperBenchmarkCard';
import { fetchHealth, simplifyMedicalText } from './services/api';
import { HealthStatus, SimplifyResponse } from './types/api';
import { AlertTriangle, Sparkles, Stethoscope } from 'lucide-react';

export const App: React.FC = () => {
  const [inputText, setInputText] = useState<string>('');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [result, setResult] = useState<SimplifyResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(true);

  const loadHealth = async () => {
    setHealthLoading(true);
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch (err: any) {
      console.warn('Backend not yet reachable:', err.message);
      setHealth(null);
    } finally {
      setHealthLoading(false);
    }
  };

  useEffect(() => {
    loadHealth();
    // Auto-poll health every 3s until backend finishes loading model
    const interval = setInterval(() => {
      if (!health?.model_loaded) {
        loadHealth();
      }
    }, 3000);
    return () => clearInterval(interval);
  }, [health?.model_loaded]);

  const handleSimplify = async () => {
    if (!inputText.trim()) {
      setError('Please enter medical text to simplify.');
      return;
    }

    setIsLoading(true);
    setError(null);

    try {
      const response = await simplifyMedicalText(inputText);
      setResult(response);
    } catch (err: any) {
      setError(err.message || 'An unexpected error occurred during simplification.');
    } finally {
      setIsLoading(false);
    }
  };

  const handleClear = () => {
    setInputText('');
    setResult(null);
    setError(null);
  };

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col">
      {/* Navigation Header */}
      <Header
        health={health}
        healthLoading={healthLoading}
        onRefreshHealth={loadHealth}
      />

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
        
        {/* Research Context Banner */}
        <div className="bg-gradient-to-r from-teal-900 via-teal-800 to-slate-900 rounded-2xl p-6 sm:p-7 text-white shadow-md relative overflow-hidden">
          <div className="absolute right-0 top-0 bottom-0 opacity-10 pointer-events-none flex items-center pr-10">
            <Stethoscope className="w-64 h-64 text-white" />
          </div>
          <div className="relative z-10 max-w-2xl">
            <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-teal-400/20 text-teal-200 border border-teal-300/30 mb-2">
              University Research Study
            </span>
            <h2 className="text-xl sm:text-2xl font-black tracking-tight text-white">
              Medical Text Simplification on Med-EASi
            </h2>
            <p className="mt-2 text-xs sm:text-sm text-teal-100/90 leading-relaxed">
              Comparative evaluation framework studying Qwen-2.5-3B-Instruct (QLoRA), FLAN-T5-XL (QLoRA), and BART-large
              with anti-leakage hygiene, readability calibration, and clinical meaning preservation checks.
            </p>
            <div className="mt-3 inline-flex items-center gap-2 text-[11px] bg-white/10 border border-white/20 rounded-full px-3 py-1 text-teal-50">
              <span className="font-semibold">Live Inference Model:</span>
              <span>
                {health?.model_loaded
                  ? `${health.model_type} (${health.device})`
                  : 'Waiting for backend connection...'}
              </span>
            </div>
          </div>
        </div>

        {/* Global Error Alert */}
        {error && (
          <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 flex items-start justify-between text-rose-900 text-sm shadow-sm">
            <div className="flex items-start space-x-3">
              <AlertTriangle className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
              <div>
                <strong className="font-bold">Error: </strong>
                <span>{error}</span>
                {error.includes('not currently loaded') && (
                  <p className="mt-1 text-xs text-rose-700">
                    Check your backend terminal and ensure <code>MODEL_PATH</code> is configured.
                  </p>
                )}
              </div>
            </div>
            <button
              onClick={() => setError(null)}
              className="text-xs font-bold text-rose-700 hover:text-rose-900 ml-4 px-2 py-1 rounded hover:bg-rose-100"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Reported Paper Benchmarks (Table I & Qualitative Audit) */}
        <PaperBenchmarkCard />

        {/* Input Card */}
        <TextInput
          text={inputText}
          onChange={setInputText}
          onSubmit={handleSimplify}
          onClear={handleClear}
          isLoading={isLoading}
          maxChars={health?.max_input_chars || 1000}
        />

        {/* Dynamic Content: Results or Helpful Empty State */}
        {result ? (
          <div className="space-y-8 animate-fadeIn">
            {/* Side-by-Side Text Comparison */}
            <ResultsComparison data={result} />

            {/* Readability Metrics Analysis */}
            <ReadabilityCard data={result} />

            {/* Safety & Meaning Preservation Heuristic Checks */}
            <SafetyCheckCard safety={result.safety_checks} />
          </div>
        ) : (
          /* Empty State Guide */
          <div className="bg-white rounded-2xl border border-dashed border-slate-300 p-8 sm:p-12 text-center max-w-3xl mx-auto shadow-sm">
            <div className="w-14 h-14 rounded-2xl bg-teal-50 border border-teal-100 flex items-center justify-center text-teal-600 mx-auto shadow-inner">
              <Sparkles className="w-7 h-7" />
            </div>
            
            <h3 className="mt-4 text-base font-bold text-slate-800">
              Ready to Simplify Medical Text
            </h3>
            
            <p className="mt-1.5 text-xs text-slate-500 max-w-lg mx-auto leading-relaxed">
              Enter a clinical sentence, prescription, or lab finding in the field above or select one of the quick test chips to view automated simplification, readability scores, and safety flags.
            </p>

            <div className="mt-8 grid grid-cols-1 sm:grid-cols-3 gap-4 text-left">
              <div className="p-4 rounded-xl bg-slate-50 border border-slate-100">
                <div className="w-6 h-6 rounded-md bg-teal-600 text-white text-xs font-bold flex items-center justify-center mb-2">
                  1
                </div>
                <h4 className="text-xs font-bold text-slate-800">T5-Small Inference</h4>
                <p className="text-[11px] text-slate-500 mt-1 leading-normal">
                  Seq2seq generation transforms medical terminology into plain language.
                </p>
              </div>

              <div className="p-4 rounded-xl bg-slate-50 border border-slate-100">
                <div className="w-6 h-6 rounded-md bg-teal-600 text-white text-xs font-bold flex items-center justify-center mb-2">
                  2
                </div>
                <h4 className="text-xs font-bold text-slate-800">Readability Scoring</h4>
                <p className="text-[11px] text-slate-500 mt-1 leading-normal">
                  Flesch Reading Ease and Flesch-Kincaid Grade Level measure accessibility.
                </p>
              </div>

              <div className="p-4 rounded-xl bg-slate-50 border border-slate-100">
                <div className="w-6 h-6 rounded-md bg-teal-600 text-white text-xs font-bold flex items-center justify-center mb-2">
                  3
                </div>
                <h4 className="text-xs font-bold text-slate-800">Meaning Checks</h4>
                <p className="text-[11px] text-slate-500 mt-1 leading-normal">
                  Heuristic checks flag changes in numbers, dosages, units, and negations.
                </p>
              </div>
            </div>
          </div>
        )}

        {/* Disclaimer Banner */}
        <DisclaimerBanner />

      </main>
    </div>
  );
};
