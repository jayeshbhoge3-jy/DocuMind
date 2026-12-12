interface CosmicBackdropProps {
  variant?: "auth" | "workspace";
  reduced?: boolean;
}

const STARS: ReadonlyArray<{ cx: number; cy: number; r: number; o: number }> = [
  { cx: 88, cy: 96, r: 1.1, o: 0.55 },
  { cx: 194, cy: 52, r: 0.9, o: 0.35 },
  { cx: 310, cy: 144, r: 1.2, o: 0.45 },
  { cx: 448, cy: 76, r: 0.8, o: 0.3 },
  { cx: 582, cy: 182, r: 1.1, o: 0.4 },
  { cx: 718, cy: 64, r: 1.3, o: 0.5 },
  { cx: 865, cy: 118, r: 0.9, o: 0.35 },
  { cx: 996, cy: 48, r: 1.2, o: 0.6 },
  { cx: 1120, cy: 166, r: 1.0, o: 0.4 },
  { cx: 1264, cy: 84, r: 1.4, o: 0.65 },
  { cx: 1358, cy: 212, r: 0.9, o: 0.35 },
  { cx: 142, cy: 288, r: 1.0, o: 0.3 },
  { cx: 268, cy: 412, r: 1.2, o: 0.4 },
  { cx: 128, cy: 618, r: 1.1, o: 0.45 },
  { cx: 384, cy: 730, r: 0.9, o: 0.3 },
  { cx: 612, cy: 660, r: 1.0, o: 0.25 },
  { cx: 844, cy: 774, r: 1.2, o: 0.35 },
  { cx: 1094, cy: 364, r: 0.8, o: 0.28 },
  { cx: 1320, cy: 478, r: 1.1, o: 0.45 },
  { cx: 1218, cy: 742, r: 1.0, o: 0.35 },
  { cx: 52, cy: 482, r: 1.2, o: 0.42 },
  { cx: 516, cy: 320, r: 0.8, o: 0.24 },
];

/**
 * Pure SVG + CSS ambient space layer (nebula washes, subtle stars, and a dark ringed planet).
 * Strictly decorative, non-interactive, and respects `prefers-reduced-motion`.
 */
export function CosmicBackdrop({ variant = "workspace", reduced = false }: CosmicBackdropProps) {
  return (
    <div
      className={`cosmic-backdrop cosmic-backdrop-${variant} ${reduced ? "is-reduced" : ""}`}
      aria-hidden="true"
    >
      <div className="cosmic-nebula cosmic-nebula-primary" />
      <div className="cosmic-nebula cosmic-nebula-secondary" />

      <svg
        className="cosmic-svg"
        viewBox="0 0 1440 900"
        preserveAspectRatio="xMidYMid slice"
        focusable="false"
      >
        <defs>
          <radialGradient id="documind-planet-body" cx="35%" cy="28%" r="72%">
            <stop offset="0%" stopColor="#1e3a6d" stopOpacity="0.85" />
            <stop offset="45%" stopColor="#0b1530" stopOpacity="0.95" />
            <stop offset="100%" stopColor="#040712" stopOpacity="1" />
          </radialGradient>

          <linearGradient id="documind-ring-stroke" x1="0%" y1="50%" x2="100%" y2="50%">
            <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.06" />
            <stop offset="28%" stopColor="#7dd3fc" stopOpacity="0.62" />
            <stop offset="65%" stopColor="#818cf8" stopOpacity="0.48" />
            <stop offset="100%" stopColor="#38bdf8" stopOpacity="0.05" />
          </linearGradient>

          <radialGradient id="documind-star-glint" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#e0f2fe" stopOpacity="0.9" />
            <stop offset="35%" stopColor="#38bdf8" stopOpacity="0.28" />
            <stop offset="100%" stopColor="#38bdf8" stopOpacity="0" />
          </radialGradient>
        </defs>

        <g className="cosmic-stars">
          {STARS.map((star, idx) => (
            <circle
              key={idx}
              cx={star.cx}
              cy={star.cy}
              r={star.r}
              fill="#e2e8f0"
              opacity={star.o}
            />
          ))}
        </g>

        <circle cx="1296" cy="116" r="22" fill="url(#documind-star-glint)" />

        <g
          className="cosmic-planet-group"
          transform={variant === "auth" ? "translate(1060, 560)" : "translate(1190, 660)"}
        >
          {/* Back arc of the orbital ring */}
          <ellipse
            cx="0"
            cy="0"
            rx="315"
            ry="76"
            transform="rotate(-17)"
            fill="none"
            stroke="url(#documind-ring-stroke)"
            strokeWidth="2.5"
            opacity="0.45"
          />

          {/* Dark planet sphere with crisp cyan rim light */}
          <circle
            cx="0"
            cy="0"
            r="168"
            fill="url(#documind-planet-body)"
            stroke="rgba(125, 211, 252, 0.24)"
            strokeWidth="1.25"
          />

          {/* Front sweeping arc */}
          <path
            d="M -302 92 A 315 76 -17 0 0 302 -92"
            fill="none"
            stroke="url(#documind-ring-stroke)"
            strokeWidth="3.5"
            strokeLinecap="round"
          />

          {/* Faint outer telemetry orbit */}
          <ellipse
            cx="0"
            cy="0"
            rx="390"
            ry="112"
            transform="rotate(-17)"
            fill="none"
            stroke="rgba(129, 140, 248, 0.14)"
            strokeWidth="1"
            strokeDasharray="4 8"
          />
        </g>
      </svg>
    </div>
  );
}
