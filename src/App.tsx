import { useState } from 'react';
import { PlayCircle } from 'lucide-react';
import ParametersPanel from './components/ParametersPanel';
import MeasureConfigPanel from './components/MeasureConfigPanel';
import InteractiveGraph from './components/InteractiveGraph';
import { GraphData } from './types';

function App() {
  const [privacyBudget, setPrivacyBudget] = useState('');
  const [selectedDataset, setSelectedDataset] = useState('');
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [criterion1, setCriterion1] = useState<string[]>([]);
  const [criterion2, setCriterion2] = useState<string[]>([]);
  const [adminMode, setAdminMode] = useState(false);

  const [mutualInformation, setMutualInformation] = useState(true);
  const [repairMaxSAT, setRepairMaxSAT] = useState(true);
  const [repairChunkSize, setRepairChunkSize] = useState(100);
  const [tupleContribution, setTupleContribution] = useState(true);
  const [tupleK, setTupleK] = useState(200);

  const [showTrueValues, setShowTrueValues] = useState(false);
  const [showModelVerificationTrue, setShowModelVerificationTrue] = useState(false);

  const [results, setResults] = useState<{
    criterion1: GraphData;
    criterion2: GraphData;
    modelCriterion1: GraphData;
    modelCriterion2: GraphData;
  } | null>(null);

  const [isRunning, setIsRunning] = useState(false);

  const handleRunAnalysis = async () => {
    setIsRunning(true);

    const mockData: GraphData = {
      labels: [],
      values: [],
      trueValues: []
    };

    if (mutualInformation) {
      mockData.labels.push('MI Proxy TVD');
      mockData.values.push(0.42 + Math.random() * 0.1);
      mockData.trueValues?.push(0.45 + Math.random() * 0.05);
    }

    if (repairMaxSAT) {
      mockData.labels.push('Repair MaxSAT');
      mockData.values.push(0.38 + Math.random() * 0.1);
      mockData.trueValues?.push(0.40 + Math.random() * 0.05);
    }

    if (tupleContribution) {
      mockData.labels.push('Tuple Contrib');
      mockData.values.push(0.35 + Math.random() * 0.1);
      mockData.trueValues?.push(0.37 + Math.random() * 0.05);
    }

    await new Promise(resolve => setTimeout(resolve, 2000));

    const mockCriterion2: GraphData = {
      labels: [...mockData.labels],
      values: mockData.values.map(v => v * (0.85 + Math.random() * 0.3)),
      trueValues: mockData.trueValues?.map(v => v * (0.85 + Math.random() * 0.3))
    };

    const mockModel1: GraphData = {
      labels: ['Sample 1', 'Sample 2', 'Sample 3', 'Sample 4'],
      values: [0.3, 0.45, 0.38, 0.42],
      trueValues: [0.32, 0.47, 0.40, 0.44]
    };

    const mockModel2: GraphData = {
      labels: ['Sample 1', 'Sample 2', 'Sample 3', 'Sample 4'],
      values: [0.28, 0.41, 0.35, 0.39],
      trueValues: [0.30, 0.43, 0.37, 0.41]
    };

    setResults({
      criterion1: mockData,
      criterion2: mockCriterion2,
      modelCriterion1: mockModel1,
      modelCriterion2: mockModel2
    });

    setIsRunning(false);
  };

  const handleRequestExplanation = async (data: GraphData, title: string): Promise<string> => {
    await new Promise(resolve => setTimeout(resolve, 1500));

    return `This graph shows unfairness measures for "${title}". The analysis includes ${data.labels.length} different estimation methods.

Key observations:
- The measures range from ${Math.min(...data.values).toFixed(3)} to ${Math.max(...data.values).toFixed(3)}
- ${data.labels[0]} shows the highest sensitivity to the selected privacy budget
- The results indicate ${data.values[0] > 0.4 ? 'moderate' : 'low'} unfairness levels in the data

These measures help quantify potential bias in the dataset under differential privacy constraints.`;
  };

  const canRun = (selectedDataset || uploadedFile) && criterion1.length > 0 && criterion2.length > 0;

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-50 to-gray-100">
      <div className="container mx-auto px-4 py-8">
        <header className="mb-8">
          <h1 className="text-4xl font-bold text-gray-800 mb-2">
            Unfairness Measures under Differential Privacy
          </h1>
          <p className="text-gray-600">
            Interactive demo for estimating unfairness in data under DP constraints
          </p>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          <div className="space-y-6">
            <ParametersPanel
              privacyBudget={privacyBudget}
              setPrivacyBudget={setPrivacyBudget}
              selectedDataset={selectedDataset}
              setSelectedDataset={setSelectedDataset}
              uploadedFile={uploadedFile}
              setUploadedFile={setUploadedFile}
              criterion1={criterion1}
              setCriterion1={setCriterion1}
              criterion2={criterion2}
              setCriterion2={setCriterion2}
              adminMode={adminMode}
              setAdminMode={setAdminMode}
            />

            <button
              onClick={handleRunAnalysis}
              disabled={!canRun || isRunning}
              className={`w-full py-3 px-6 rounded-lg font-semibold text-white flex items-center justify-center gap-2 transition-all ${
                canRun && !isRunning
                  ? 'bg-blue-600 hover:bg-blue-700 shadow-md hover:shadow-lg'
                  : 'bg-gray-400 cursor-not-allowed'
              }`}
            >
              <PlayCircle className="w-5 h-5" />
              {isRunning ? 'Running Analysis...' : 'Run Analysis'}
            </button>
          </div>

          <div className="space-y-6">
            <div className="bg-white rounded-lg p-6 shadow-sm border border-gray-200">
              <h2 className="text-2xl font-bold mb-6 text-gray-800">Results</h2>

              <MeasureConfigPanel
                mutualInformation={mutualInformation}
                setMutualInformation={setMutualInformation}
                repairMaxSAT={repairMaxSAT}
                setRepairMaxSAT={setRepairMaxSAT}
                repairChunkSize={repairChunkSize}
                setRepairChunkSize={setRepairChunkSize}
                tupleContribution={tupleContribution}
                setTupleContribution={setTupleContribution}
                tupleK={tupleK}
                setTupleK={setTupleK}
              />

              {results && (
                <div className="mt-6 space-y-6">
                  <div className="space-y-4">
                    <InteractiveGraph
                      title="Criterion 1 Graph"
                      data={results.criterion1}
                      showTrueValues={adminMode && showTrueValues}
                      onRequestExplanation={handleRequestExplanation}
                    />

                    <InteractiveGraph
                      title="Criterion 2 Graph"
                      data={results.criterion2}
                      showTrueValues={adminMode && showTrueValues}
                      onRequestExplanation={handleRequestExplanation}
                    />

                    {adminMode && (
                      <div className="flex items-center">
                        <input
                          type="checkbox"
                          id="showTrueValues"
                          checked={showTrueValues}
                          onChange={(e) => setShowTrueValues(e.target.checked)}
                          className="w-4 h-4 text-blue-600 border-gray-300 rounded focus:ring-blue-500"
                        />
                        <label htmlFor="showTrueValues" className="ml-2 text-sm font-medium text-gray-700">
                          Show true values
                        </label>
                      </div>
                    )}
                  </div>

                  <div className="border-t border-gray-200 pt-6">
                    <h3 className="text-xl font-bold mb-4 text-gray-800">Model Verification</h3>

                    <div className="space-y-4">
                      <InteractiveGraph
                        title="Criterion 1 Verification"
                        data={results.modelCriterion1}
                        showTrueValues={adminMode && showModelVerificationTrue}
                        onRequestExplanation={handleRequestExplanation}
                      />

                      <InteractiveGraph
                        title="Criterion 2 Verification"
                        data={results.modelCriterion2}
                        showTrueValues={adminMode && showModelVerificationTrue}
                        onRequestExplanation={handleRequestExplanation}
                      />

                      {adminMode && (
                        <div className="flex items-center">
                          <input
                            type="checkbox"
                            id="showModelTrue"
                            checked={showModelVerificationTrue}
                            onChange={(e) => setShowModelVerificationTrue(e.target.checked)}
                            className="w-4 h-4 text-blue-600 border-gray-300 rounded focus:ring-blue-500"
                          />
                          <label htmlFor="showModelTrue" className="ml-2 text-sm font-medium text-gray-700">
                            Show true values
                          </label>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {!results && (
                <div className="mt-6 p-8 border-2 border-dashed border-gray-300 rounded-lg text-center">
                  <p className="text-gray-500">
                    Configure parameters and run analysis to see results
                  </p>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
