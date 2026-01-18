/**
 * ErrorModal.tsx - Error Display Modal
 * 
 * Displays centered error messages in a modal dialog with a close button.
 * Shows default message "Oops, something went wrong! Please try again"
 * or custom error text if provided.
 */

export interface ErrorModalProps {
  isOpen: boolean;
  message?: string;
  onClose: () => void;
}

export default function ErrorModal({ isOpen, message, onClose }: ErrorModalProps) {
  if (!isOpen) return null;

  const displayMessage = message?.trim() 
    ? message 
    : "Oops, something went wrong! Please try again";

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50">
      {/* Modal box */}
      <div className="bg-white rounded-lg shadow-2xl p-4 max-w-sm w-full mx-4">
        {/* Error icon */}
        <div className="mb-3 flex justify-center">
          <div className="rounded-full bg-red-100 p-2">
            <svg
              className="h-5 w-5 text-red-600"
              fill="none"
              viewBox="0 0 24 24"
              strokeWidth={1.5}
              stroke="currentColor"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z"
              />
            </svg>
          </div>
        </div>

        {/* Error message */}
        <h3 className="text-base font-semibold text-gray-900 text-center mb-1">
          Error
        </h3>
        <p className="text-gray-600 text-center text-xs leading-relaxed mb-4">
          {displayMessage}
        </p>

        {/* Close button */}
        <button
          onClick={onClose}
          className="w-full px-3 py-1.5 bg-red-600 hover:bg-red-700 text-white font-medium text-sm rounded-lg transition duration-200 active:scale-95"
        >
          Close
        </button>
      </div>
    </div>
  );
}
