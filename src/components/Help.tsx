/**
 * Help.tsx - The question mark and its tip
 *
 * One object, right after the word it explains: beside the configuration labels, inside each picker
 * option, and in the legend of the explanation. It is sized by the text it follows, and the mark is
 * placed by its own outline, like the step numbers. The tip opens on hover and on focus, so it is reachable
 * from the keyboard without being a dialog.
 */

export default function Help({
  about,
  children,
  id,
}: {
  /** Completes "About ..." for the screen-reader label. */
  about: string;
  children: React.ReactNode;
  id?: string;
}) {
  return (
    <span className="help">
      <button type="button" aria-label={`About ${about}`} aria-describedby={id}>
        <svg viewBox="-50 -50 100 100" aria-hidden="true">
          <text textAnchor="middle" fontSize="74" y="25.7">
            ?
          </text>
        </svg>
      </button>
      <span className="tip" id={id} role="tooltip">
        {children}
      </span>
    </span>
  );
}
