interface MeasureConfigPanelProps {
  mutualInformation: boolean;
  setMutualInformation: (value: boolean) => void;
  repairMaxSAT: boolean;
  setRepairMaxSAT: (value: boolean) => void;
  repairChunkSize: number;
  setRepairChunkSize: (value: number) => void;
  tupleContribution: boolean;
  setTupleContribution: (value: boolean) => void;
  tupleK: number;
  setTupleK: (value: number) => void;
}

export default function MeasureConfigPanel({
  mutualInformation,
  setMutualInformation,
  repairMaxSAT,
  setRepairMaxSAT,
  repairChunkSize,
  setRepairChunkSize,
  tupleContribution,
  setTupleContribution,
  tupleK,
  setTupleK
}: MeasureConfigPanelProps) {
  return (
    <div className="bg-white rounded-lg p-6 shadow-sm border border-gray-200">
      <h3 className="text-xl font-bold mb-4 text-gray-800">Measure Estimation</h3>

      <div className="space-y-4">
        <div className="flex items-center">
          <input
            type="checkbox"
            id="mutualInfo"
            checked={mutualInformation}
            onChange={(e) => setMutualInformation(e.target.checked)}
            className="w-4 h-4 text-blue-600 border-gray-300 rounded focus:ring-blue-500"
          />
          <label htmlFor="mutualInfo" className="ml-2 text-sm font-medium text-gray-700">
            Mutual Information Proxy TVD
          </label>
        </div>

        <div className="space-y-2">
          <div className="flex items-center">
            <input
              type="checkbox"
              id="repairMaxSAT"
              checked={repairMaxSAT}
              onChange={(e) => setRepairMaxSAT(e.target.checked)}
              className="w-4 h-4 text-blue-600 border-gray-300 rounded focus:ring-blue-500"
            />
            <label htmlFor="repairMaxSAT" className="ml-2 text-sm font-medium text-gray-700">
              Repair MaxSAT Proxy
            </label>
          </div>
          {repairMaxSAT && (
            <div className="ml-6">
              <label className="block text-xs text-gray-600 mb-1">
                Chunk size:
              </label>
              <input
                type="number"
                value={repairChunkSize}
                onChange={(e) => setRepairChunkSize(parseInt(e.target.value) || 100)}
                min="1"
                className="w-32 px-3 py-1 border border-gray-300 rounded focus:ring-2 focus:ring-blue-500 focus:border-transparent text-sm"
              />
            </div>
          )}
        </div>

        <div className="space-y-2">
          <div className="flex items-center">
            <input
              type="checkbox"
              id="tupleContribution"
              checked={tupleContribution}
              onChange={(e) => setTupleContribution(e.target.checked)}
              className="w-4 h-4 text-blue-600 border-gray-300 rounded focus:ring-blue-500"
            />
            <label htmlFor="tupleContribution" className="ml-2 text-sm font-medium text-gray-700">
              Tuple Contribution
            </label>
          </div>
          {tupleContribution && (
            <div className="ml-6">
              <label className="block text-xs text-gray-600 mb-1">
                k value:
              </label>
              <input
                type="number"
                value={tupleK}
                onChange={(e) => setTupleK(parseInt(e.target.value) || 200)}
                min="1"
                className="w-32 px-3 py-1 border border-gray-300 rounded focus:ring-2 focus:ring-blue-500 focus:border-transparent text-sm"
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
