/**
 * ErrorModal.tsx - Something went wrong
 *
 * The same boxed object as the explanation dialog, one size smaller: a ruled head with the
 * heading and a Close button, and the message underneath. A run that fails says why here rather
 * than in the sheet, so a failed run never leaves a half-drawn result behind.
 */

import { useEffect, useRef } from 'react';

export interface ErrorModalProps {
  isOpen: boolean;
  message?: string;
  onClose: () => void;
}

export default function ErrorModal({ isOpen, message, onClose }: ErrorModalProps) {
  const ref = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (isOpen && !d.open) d.showModal();
    if (!isOpen && d.open) d.close();
  }, [isOpen]);

  const text = message?.trim() ? message : 'Oops, something went wrong! Please try again';

  return (
    <dialog
      className="ed-modal"
      ref={ref}
      aria-labelledby="ed-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === ref.current) onClose();
      }}
    >
      <div className="xhead">
        <h3 id="ed-title">Error</h3>
        <button className="btn" type="button" onClick={onClose}>
          Close
        </button>
      </div>
      <p className="msg">{text}</p>
    </dialog>
  );
}
