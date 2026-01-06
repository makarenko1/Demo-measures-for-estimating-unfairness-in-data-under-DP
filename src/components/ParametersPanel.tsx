import { Upload } from 'lucide-react';

interface ParametersPanelProps {
  privacyBudget: string;
  setPrivacyBudget: (value: string) => void;
  selectedDataset: string;
  setSelectedDataset: (value: string) => void;
  uploadedFile: File | null;
  setUploadedFile: (file: File | null) => void;
  criterion1: string[];
  setCriterion1: (value: string[]) => void;
  criterion2: string[];
  setCriterion2: (value: string[]) => void;
  adminMode: boolean;
  setAdminMode: (value: boolean) => void;
}

const PRELOADED_DATASETS = [
  'Adult',
  'IPUMS-CPS (Census)',
  'Stackoverflow',
  'Compas',
  'Healthcare'
];

const AVAILABLE_ATTRIBUTES = [
  'education',
  'sex',
  'race',
  'health',
  'income',
  'country',
  'remote_work',
  'employment',
  'recidivism',
  'age',
  'complications'
];

export default function ParametersPanel({
  privacyBudget,
  setPrivacyBudget,
  selectedDataset,
  setSelectedDataset,
  uploadedFile,
  setUploadedFile,
  criterion1,
  setCriterion1,
  criterion2,
  setCriterion2,
  adminMode,
  setAdminMode
}: ParametersPanelProps) {
  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      setUploadedFile(file);
      setSelectedDataset('');
    }
  };

  return (
    <div className="bg-white rounded-lg p-6 shadow-sm border border-gray-200 h-full">
      <h2 className="text-2xl font-bold mb-6 text-gray-800">Parameters Configuration</h2>

      <div className="space-y-6">
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Privacy Budget
            <span className="text-gray-500 text-xs ml-2">(leave empty for infinite)</span>
          </label>
          <input
            type="text"
            value={privacyBudget}
            onChange={(e) => setPrivacyBudget(e.target.value)}
            placeholder="e.g., 1.0"
            className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent"
          />
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Preloaded Datasets
          </label>
          <select
            value={selectedDataset}
            onChange={(e) => {
              setSelectedDataset(e.target.value);
              setUploadedFile(null);
            }}
            className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent"
          >
            <option value="">Select a dataset...</option>
            {PRELOADED_DATASETS.map((dataset) => (
              <option key={dataset} value={dataset}>
                {dataset}
              </option>
            ))}
          </select>
        </div>

        <div className="text-center text-sm text-gray-500 font-medium">OR</div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Upload Dataset
          </label>
          <label className="flex items-center justify-center w-full px-4 py-3 border-2 border-dashed border-gray-300 rounded-lg cursor-pointer hover:border-blue-500 hover:bg-blue-50 transition-colors">
            <Upload className="w-5 h-5 mr-2 text-gray-500" />
            <span className="text-sm text-gray-600">
              {uploadedFile ? uploadedFile.name : 'Choose CSV file'}
            </span>
            <input
              type="file"
              accept=".csv"
              onChange={handleFileUpload}
              className="hidden"
            />
          </label>
          {uploadedFile && (
            <p className="mt-2 text-xs text-green-600">
              Dataset loaded: {uploadedFile.name}
            </p>
          )}
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Choose Criterion 1
          </label>
          <select
            multiple
            value={criterion1}
            onChange={(e) => {
              const selected = Array.from(e.target.selectedOptions, option => option.value);
              setCriterion1(selected);
            }}
            className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent h-24"
          >
            {AVAILABLE_ATTRIBUTES.map((attr) => (
              <option key={attr} value={attr}>
                {attr}
              </option>
            ))}
          </select>
          <p className="mt-1 text-xs text-gray-500">Hold Ctrl/Cmd to select multiple</p>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Choose Criterion 2
          </label>
          <select
            multiple
            value={criterion2}
            onChange={(e) => {
              const selected = Array.from(e.target.selectedOptions, option => option.value);
              setCriterion2(selected);
            }}
            className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent h-24"
          >
            {AVAILABLE_ATTRIBUTES.map((attr) => (
              <option key={attr} value={attr}>
                {attr}
              </option>
            ))}
          </select>
          <p className="mt-1 text-xs text-gray-500">Hold Ctrl/Cmd to select multiple</p>
        </div>

        <div className="flex items-center">
          <input
            type="checkbox"
            id="adminMode"
            checked={adminMode}
            onChange={(e) => setAdminMode(e.target.checked)}
            className="w-4 h-4 text-blue-600 border-gray-300 rounded focus:ring-blue-500"
          />
          <label htmlFor="adminMode" className="ml-2 text-sm font-medium text-gray-700">
            Admin Mode
            <span className="block text-xs text-gray-500 font-normal">
              Allows to see the true measure values
            </span>
          </label>
        </div>
      </div>
    </div>
  );
}
