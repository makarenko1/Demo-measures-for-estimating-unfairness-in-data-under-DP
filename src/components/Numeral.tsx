/**
 * Numeral.tsx - A step's number, centred in its circle
 *
 * Text laid out by CSS is centred by its line box and snapped to whole pixels, which leaves a
 * digit visibly off centre in a small circle, and differently on screen and in print. Here the
 * digit is placed by the centre of its own outline, so it is exact at every size.
 */

/** The centre of each digit's outline in Jost Bold, in em: right of its advance's middle, and above the baseline. */
const CENTRE: Record<number, [number, number]> = {
  1: [-0.018, 0.357],
  2: [-0.011, 0.357],
  3: [0.009, 0.349],
  4: [-0.014, 0.351],
  5: [0.001, 0.344],
};
const SIZE = 60; // % of the circle

export default function Numeral({ n }: { n: number }) {
  const [x, y] = CENTRE[n] ?? [0, 0.35];
  return (
    <svg className="numeral" viewBox="-50 -50 100 100" aria-hidden="true">
      <text textAnchor="middle" fontSize={SIZE} x={-x * SIZE} y={y * SIZE}>
        {n}
      </text>
    </svg>
  );
}
