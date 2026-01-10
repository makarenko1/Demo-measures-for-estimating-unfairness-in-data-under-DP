import { ReactNode, useState } from 'react';

export default function Tooltip({
  label,
  children,
}: {
  label: string;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);

  return (
    <span
      className="relative inline-flex"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      onFocus={() => setOpen(true)}
      onBlur={() => setOpen(false)}
      tabIndex={-1}
    >
      {children}
      {open && (
        <span
          className="absolute z-50 left-1/2 -translate-x-1/2 top-full mt-2 w-72 rounded-xl border border-white/15 bg-ink-900/95 px-3 py-2 text-xs text-white/90 shadow-glowSm"
          role="tooltip"
        >
          <span className="block font-semibold text-white/95 mb-1">Info</span>
          <span className="block text-white/80 leading-relaxed">{label}</span>
        </span>
      )}
    </span>
  );
}
