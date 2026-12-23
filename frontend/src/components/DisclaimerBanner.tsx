import { Scale } from 'lucide-react';

export const DisclaimerBanner: React.FC = () => {
  return (
    <footer className="mt-12 mb-8 text-xs text-slate-500">
      <div className="bg-slate-100/80 rounded-xl p-4 border border-slate-200/80 space-y-2">
        <div className="flex items-center space-x-2 text-slate-700 font-bold">
          <Scale className="w-4 h-4 text-slate-600" />
          <span>Research Prototype Disclaimer & Ethical Notice</span>
        </div>
        <p className="leading-relaxed">
          <strong>MedSimplify</strong> is an experimental academic prototype supporting the research study: 
          <em> “Medical Text Simplification on Med-EASi: A Comparative Evaluation of Qwen, FLAN-T5, and BART.”</em>
        </p>
        <p className="leading-relaxed">
          This system is <strong>not clinically validated</strong> and does <strong>not provide medical advice, diagnosis, or treatment recommendations</strong>. 
          Automated simplification models (including Qwen-2.5-3B-Instruct, FLAN-T5-XL, and BART) can inadvertently omit clinical context, introduce unsupported inferences, alter dosages, or misinterpret negation. 
          Patients and readers must never adjust prescriptions, therapies, or healthcare decisions based on this output. Always consult a licensed medical practitioner for healthcare concerns.
        </p>
      </div>
    </footer>
  );
};
