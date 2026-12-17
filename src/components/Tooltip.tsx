/**
 * Tooltip.tsx - Reusable Tooltip Component
 * 
 * Displays help text or additional information on hover.
 * Used throughout the app for explaining concepts like:
 * - Differential privacy and epsilon
 * - Fairness criteria format
 * - Measure explanations
 * 
 * Usage:
 * <Tooltip label="Explanation text here">
 *   <IconComponent />
 * </Tooltip>
 */

import { ReactNode, useState } from 'react';

/**
 * Tooltip component
 * Shows help text on hover above the trigger element
 * 
 * @param label - The tooltip text to display
 * @param children - The trigger element (usually a help icon)
 */
export default function Tooltip({
  label,
  children,
  wide = false,
}: {
  /** Plain text, or markup -- the measure and model pickers pass a list of
   *  every option with its description, so one icon explains a whole category. */
  label: ReactNode;
  children: ReactNode;
  /** Roomier box, for a tooltip holding more than a sentence or two. */
  wide?: boolean;
}) {
  const [open, setOpen] = useState(false);

  return (
    <span
      className="relative inline-flex"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      {children}
      {open && (
        <span
          className={
            'absolute z-50 top-full mt-2 rounded-xl border border-white/15 ' +
            'bg-ink-900/95 px-3 py-2 text-lg text-white/90 shadow-glowSm ' +
            (wide
              ? 'right-0 w-[min(28rem,calc(100vw-2rem))]'
              : 'left-1/2 -translate-x-1/2 w-64')
          }
          role="tooltip"
        >
          <span className="block font-semibold text-white/95 mb-1">Info</span>
          <span className="block text-white/80 leading-relaxed font-normal">{label}</span>
        </span>
      )}
    </span>
  );
}
