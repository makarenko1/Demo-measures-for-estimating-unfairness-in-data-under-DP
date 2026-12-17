/**
 * Logo.tsx - the application mark.
 *
 * A shield enclosing two bars of unequal height: the shield is the privacy
 * guarantee, the bars are the thing being measured through it -- the gap in
 * unfairness between two criteria sets. The bars are drawn in the same sky and
 * fuchsia the histograms use for criteria set 1 and criteria set 2, so the mark
 * and the charts read as one system, and the taller bar carries the hatch the
 * charts use for a noisy value.
 *
 * Inline SVG rather than an image file: it scales to any header size, needs no
 * asset pipeline, and can pick its own colours per theme.
 */

export default function Logo({
  size = 56,
  isLight = false,
  className = '',
}: {
  size?: number;
  isLight?: boolean;
  className?: string;
}) {
  // The shield outline carries the brand gradient on both themes. The bars step
  // one shade darker on the light theme, where the 400-weights used on the dark
  // card would wash out against white.
  const bar1 = isLight ? '#0284c7' : '#38bdf8'; // sky   - criteria set 1
  const bar2 = isLight ? '#c026d3' : '#e879f9'; // fuchsia - criteria set 2
  const baseline = isLight ? 'rgba(15,23,42,0.55)' : 'rgba(255,255,255,0.55)';
  const uid = isLight ? 'lgt' : 'drk';

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 48 48"
      fill="none"
      role="img"
      aria-label="EquiPriv"
      className={className}
    >
      <defs>
        <linearGradient id={`shield-${uid}`} x1="0" y1="0" x2="48" y2="48" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#0ea5e9" />
          <stop offset="55%" stopColor="#ff4fd8" />
          <stop offset="100%" stopColor="#a855f7" />
        </linearGradient>
        {/* Same 45-degree hatch the charts use to mark a differentially private value. */}
        <pattern id={`logohatch-${uid}`} width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="4" height="4" fill={bar1} />
          <line x1="0" y1="0" x2="0" y2="4" stroke="rgba(255,255,255,0.55)" strokeWidth="1.6" />
        </pattern>
      </defs>

      {/* Shield: a faint wash so the bars sit on something, then the gradient edge. */}
      <path
        d="M24 3.2 L41.4 9.1 V23.6 C41.4 33.6 33.7 40.9 24 44.8 C14.3 40.9 6.6 33.6 6.6 23.6 V9.1 Z"
        fill={isLight ? 'rgba(14,165,233,0.07)' : 'rgba(255,255,255,0.06)'}
        stroke={`url(#shield-${uid})`}
        strokeWidth="2.6"
        strokeLinejoin="round"
      />

      {/* The measured gap. Left bar is taller, and hatched as a noisy release. */}
      <rect x="15.4" y="16.2" width="6.4" height="18.4" rx="1.6" fill={`url(#logohatch-${uid})`} />
      <rect x="25.8" y="24.6" width="6.4" height="10" rx="1.6" fill={bar2} />

      <line
        x1="12.6"
        y1="35.6"
        x2="35.4"
        y2="35.6"
        stroke={baseline}
        strokeWidth="1.7"
        strokeLinecap="round"
      />
    </svg>
  );
}
