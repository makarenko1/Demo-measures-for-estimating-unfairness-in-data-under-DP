import { useState, useRef, useEffect } from 'react';
import { HelpCircle } from 'lucide-react';

interface GraphData {
  labels: string[];
  values: number[];
  trueValues?: number[];
}

interface InteractiveGraphProps {
  title: string;
  data: GraphData;
  showTrueValues: boolean;
  onRequestExplanation?: (graphData: GraphData, title: string) => Promise<string>;
}

export default function InteractiveGraph({
  title,
  data,
  showTrueValues,
  onRequestExplanation
}: InteractiveGraphProps) {
  const [isHovering, setIsHovering] = useState(false);
  const [holdProgress, setHoldProgress] = useState(0);
  const [showExplanation, setShowExplanation] = useState(false);
  const [explanation, setExplanation] = useState('');
  const [isLoadingExplanation, setIsLoadingExplanation] = useState(false);
  const holdTimerRef = useRef<number | null>(null);
  const holdStartTimeRef = useRef<number | null>(null);
  const animationFrameRef = useRef<number | null>(null);

  const HOLD_DURATION = 10000;

  const updateProgress = () => {
    if (holdStartTimeRef.current) {
      const elapsed = Date.now() - holdStartTimeRef.current;
      const progress = Math.min((elapsed / HOLD_DURATION) * 100, 100);
      setHoldProgress(progress);

      if (progress < 100) {
        animationFrameRef.current = requestAnimationFrame(updateProgress);
      }
    }
  };

  const handleMouseDown = () => {
    holdStartTimeRef.current = Date.now();
    setHoldProgress(0);

    animationFrameRef.current = requestAnimationFrame(updateProgress);

    holdTimerRef.current = window.setTimeout(async () => {
      setHoldProgress(100);
      setIsLoadingExplanation(true);

      if (onRequestExplanation) {
        try {
          const exp = await onRequestExplanation(data, title);
          setExplanation(exp);
          setShowExplanation(true);
        } catch (error) {
          setExplanation('Failed to generate explanation. Please try again.');
          setShowExplanation(true);
        }
      } else {
        setExplanation('This graph shows the estimated unfairness measures across different methods.');
        setShowExplanation(true);
      }

      setIsLoadingExplanation(false);
    }, HOLD_DURATION);
  };

  const handleMouseUp = () => {
    if (holdTimerRef.current) {
      clearTimeout(holdTimerRef.current);
      holdTimerRef.current = null;
    }
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
      animationFrameRef.current = null;
    }
    holdStartTimeRef.current = null;
    setHoldProgress(0);
  };

  const handleMouseLeave = () => {
    setIsHovering(false);
    handleMouseUp();
  };

  useEffect(() => {
    return () => {
      if (holdTimerRef.current) clearTimeout(holdTimerRef.current);
      if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
    };
  }, []);

  const maxValue = Math.max(
    ...data.values,
    ...(showTrueValues && data.trueValues ? data.trueValues : [])
  );

  return (
    <div className="bg-white rounded-lg p-6 shadow-sm border border-gray-200">
      <h3 className="text-lg font-semibold mb-4 text-gray-800">{title}</h3>

      <div
        className="relative"
        onMouseEnter={() => setIsHovering(true)}
        onMouseLeave={handleMouseLeave}
        onMouseDown={handleMouseDown}
        onMouseUp={handleMouseUp}
        style={{ cursor: 'pointer', userSelect: 'none' }}
      >
        <div className="h-64 flex items-end justify-around gap-2 p-4 bg-gray-50 rounded border border-gray-200">
          {data.labels.map((label, index) => (
            <div key={index} className="flex-1 flex flex-col items-center gap-2">
              <div className="w-full flex flex-col items-center gap-1 h-full justify-end">
                {showTrueValues && data.trueValues && (
                  <div
                    className="w-full bg-blue-400 rounded-t transition-all duration-300"
                    style={{
                      height: `${(data.trueValues[index] / maxValue) * 100}%`,
                      minHeight: '4px'
                    }}
                  />
                )}
                <div
                  className="w-full bg-blue-600 rounded-t transition-all duration-300"
                  style={{
                    height: `${(data.values[index] / maxValue) * 100}%`,
                    minHeight: '4px'
                  }}
                />
              </div>
              <span className="text-xs text-gray-600 text-center break-words w-full">
                {label}
              </span>
            </div>
          ))}
        </div>

        {isHovering && !showExplanation && (
          <div className="absolute inset-0 bg-black bg-opacity-50 flex items-center justify-center rounded pointer-events-none">
            <div className="bg-white px-4 py-3 rounded-lg shadow-lg flex items-center gap-2">
              <HelpCircle className="w-5 h-5 text-blue-600" />
              <span className="text-sm font-medium text-gray-700">
                Hold 10 seconds for explanation
              </span>
            </div>
          </div>
        )}

        {holdProgress > 0 && holdProgress < 100 && (
          <div className="absolute bottom-0 left-0 right-0 h-1 bg-gray-200 rounded-b">
            <div
              className="h-full bg-blue-600 transition-all duration-100 rounded-b"
              style={{ width: `${holdProgress}%` }}
            />
          </div>
        )}

        {isLoadingExplanation && (
          <div className="absolute inset-0 bg-white bg-opacity-95 flex items-center justify-center rounded">
            <div className="flex flex-col items-center gap-3">
              <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
              <span className="text-sm text-gray-600">Generating explanation...</span>
            </div>
          </div>
        )}
      </div>

      {showExplanation && (
        <div className="mt-4 p-4 bg-blue-50 border border-blue-200 rounded-lg">
          <div className="flex justify-between items-start mb-2">
            <h4 className="font-semibold text-blue-900">Explanation</h4>
            <button
              onClick={() => setShowExplanation(false)}
              className="text-blue-600 hover:text-blue-800 text-sm font-medium"
            >
              Close
            </button>
          </div>
          <p className="text-sm text-gray-700 whitespace-pre-wrap">{explanation}</p>
        </div>
      )}

      {showTrueValues && data.trueValues && (
        <div className="mt-3 flex items-center gap-4 text-xs">
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 bg-blue-600 rounded"></div>
            <span className="text-gray-600">Estimated</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 bg-blue-400 rounded"></div>
            <span className="text-gray-600">True Values</span>
          </div>
        </div>
      )}
    </div>
  );
}
