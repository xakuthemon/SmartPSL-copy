/** Latentis mark: a latent variable (ellipse) fed by three indicators. */
export function Logo({ size = 18 }: { size?: number }) {
  return (
    <svg viewBox="0 0 64 64" width={size} height={size} aria-hidden="true">
      <rect width="64" height="64" rx="14" fill="#0b6e69" />
      <ellipse cx="38" cy="32" rx="16" ry="12" fill="none" stroke="#f4fbfa" strokeWidth="4" />
      <rect x="6" y="14" width="10" height="7" rx="2" fill="#ffb4a2" />
      <rect x="6" y="28.5" width="10" height="7" rx="2" fill="#ffb4a2" />
      <rect x="6" y="43" width="10" height="7" rx="2" fill="#ffb4a2" />
      <path d="M16 17.5 L23 27 M16 32 H22 M16 46.5 L23 37" stroke="#f4fbfa" strokeWidth="2.6" strokeLinecap="round" />
    </svg>
  );
}
