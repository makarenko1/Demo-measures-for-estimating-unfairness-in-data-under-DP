/**
 * Logo.tsx - the application mark.
 *
 * An app-icon tile in the brand gradient holding a white shield (the privacy
 * guarantee) with an equals sign inside it (fairness: the two criteria sets
 * should score the same). The lower bar of the equals sign is broken in two,
 * the way a differentially private release is the true value with noise added.
 * A solid tile reads at small sizes and on both themes, where the earlier
 * outline-only shield washed out.
 *
 * Inline SVG rather than an image file: it scales to any header size and needs
 * no asset pipeline.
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
        <linearGradient id={`tile-${uid}`} x1="4" y1="4" x2="44" y2="44" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#0ea5e9" />
          <stop offset="52%" stopColor="#8b5cf6" />
          <stop offset="100%" stopColor="#ec4899" />
        </linearGradient>
        <linearGradient id={`sheen-${uid}`} x1="24" y1="2" x2="24" y2="30" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#ffffff" stopOpacity="0.28" />
          <stop offset="100%" stopColor="#ffffff" stopOpacity="0" />
        </linearGradient>
      </defs>

      {/* Tile with a soft top sheen. */}
      <rect x="2" y="2" width="44" height="44" rx="12" fill={`url(#tile-${uid})`} />
      <rect x="2" y="2" width="44" height="44" rx="12" fill={`url(#sheen-${uid})`} />

      {/* Shield. */}
      <path
        d="M24 9.2 L35.2 13.2 V22.8 C35.2 30.4 30.4 35.8 24 38.8 C17.6 35.8 12.8 30.4 12.8 22.8 V13.2 Z"
        fill="rgba(255,255,255,0.16)"
        stroke="#ffffff"
        strokeWidth="2.4"
        strokeLinejoin="round"
      />

      {/* Equals sign: a solid bar over a broken (noisy) one. */}
      <rect x="17" y="17.6" width="14" height="3.6" rx="1.8" fill="#ffffff" />
      <rect x="17" y="24.6" width="6.1" height="3.6" rx="1.8" fill="#ffffff" />
      <rect x="24.9" y="24.6" width="6.1" height="3.6" rx="1.8" fill="#ffffff" />
    </svg>
  );
}
