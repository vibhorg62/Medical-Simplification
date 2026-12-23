import React from 'react';
import { Stethoscope, Activity, CheckCircle2, AlertTriangle, Cpu } from 'lucide-react';
import { HealthStatus } from '../types/api';

interface HeaderProps {
  health: HealthStatus | null;
  healthLoading: boolean;
  onRefreshHealth: () => void;
}

export const Header: React.FC<HeaderProps> = ({ health, healthLoading, onRefreshHealth }) => {
  return (
    <header className="bg-white border-b border-slate-200 sticky top-0 z-40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between py-4 gap-4">
          
          {/* Logo & Branding */}
          <div className="flex items-center space-x-3.5">
            <div className="w-11 h-11 rounded-xl bg-teal-600 flex items-center justify-center text-white shadow-md shadow-teal-600/20">
              <Stethoscope className="w-6 h-6" />
            </div>
            <div>
              <div className="flex items-center space-x-2.5">
                <h1 className="text-xl font-bold text-slate-900 tracking-tight">MedSimplify</h1>
                <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-semibold bg-teal-50 text-teal-700 border border-teal-200">
                  Research Prototype
                </span>
              </div>
              <p className="text-xs text-slate-500 font-medium mt-0.5">
                Medical language, made easier to understand.
              </p>
            </div>
          </div>

          {/* Model Status Pill */}
          <div className="flex items-center space-x-2 self-stretch sm:self-auto justify-between sm:justify-end">
            <button
              onClick={onRefreshHealth}
              title="Click to refresh model connection status"
              className="inline-flex items-center space-x-2 px-3 py-1.5 rounded-lg text-xs font-medium border border-slate-200 bg-slate-50 hover:bg-slate-100 text-slate-700 transition"
            >
              {healthLoading ? (
                <>
                  <Activity className="w-3.5 h-3.5 text-slate-400 animate-spin" />
                  <span>Connecting...</span>
                </>
              ) : health?.model_loaded ? (
                <>
                  <CheckCircle2 className="w-3.5 h-3.5 text-teal-600" />
                  <span className="font-semibold text-slate-800 truncate max-w-[220px]" title={health.model_name}>
                    {health.model_name}
                  </span>
                  <span className="text-slate-400">|</span>
                  <span className="text-xs text-teal-700 font-medium bg-teal-50 px-1.5 py-0.5 rounded whitespace-nowrap">
                    {health.model_type.includes('Baseline') || health.model_type.includes('Zero-Shot')
                      ? 'Zero-Shot Baseline'
                      : 'Fine-tuned'}
                  </span>
                  {health.inference_mode === 'remote' && (
                    <>
                      <span className="text-slate-400">|</span>
                      <span className="text-[10px] font-bold uppercase bg-indigo-50 text-indigo-700 border border-indigo-200 px-1.5 py-0.5 rounded">
                        Remote GPU
                      </span>
                    </>
                  )}
                  <span className="text-slate-400">|</span>
                  <span className="flex items-center text-slate-500 uppercase whitespace-nowrap">
                    <Cpu className="w-3 h-3 mr-1 text-slate-400" />
                    {health.device}
                  </span>
                </>
              ) : (
                <>
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-500" />
                  <span className="text-amber-700 font-medium">Backend Offline / Model Loading</span>
                </>
              )}
            </button>
          </div>

        </div>
      </div>
    </header>
  );
};
