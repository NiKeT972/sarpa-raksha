// Small, neat Sarpa Raksha snake mark + AI-assistant mark.
// Snake body #4CAF50, scale detail #2E7D32, mouth/tongue red.

export function SarpaLogo({ size = 28 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" aria-label="Sarpa Raksha">
      {/* coiled S body */}
      <path d="M22 56 C 8 48, 10 33, 24 31 C 40 29, 46 20, 38 12"
            fill="none" stroke="#4CAF50" strokeWidth="7.5" strokeLinecap="round" />
      {/* scale detail */}
      <circle cx="19" cy="46" r="2" fill="#2E7D32" />
      <circle cx="24" cy="37" r="2" fill="#2E7D32" />
      <circle cx="31" cy="31" r="2" fill="#2E7D32" />
      <circle cx="38" cy="24" r="2" fill="#2E7D32" />
      {/* head */}
      <circle cx="38" cy="12" r="6.5" fill="#4CAF50" />
      <circle cx="40" cy="10" r="1.5" fill="#01153e" />
      {/* red forked tongue */}
      <path d="M38 5.5 l0 -4 M36.4 -1 l1.6 2.5 l1.6 -2.5"
            transform="translate(0 6)" stroke="#e53935" strokeWidth="1.7" fill="none" strokeLinecap="round" />
    </svg>
  );
}

export function AssistantLogo({ size = 26 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg" aria-label="AI assistant">
      <line x1="20" y1="3.5" x2="20" y2="10" stroke="#2E7D32" strokeWidth="2" />
      <circle cx="20" cy="3.2" r="2.4" fill="#e53935" />
      <rect x="7" y="10" width="26" height="20" rx="8" fill="#4CAF50" />
      <circle cx="15" cy="20" r="2.7" fill="#01153e" />
      <circle cx="25" cy="20" r="2.7" fill="#01153e" />
      <path d="M15 25.5 q5 3 10 0" stroke="#01153e" strokeWidth="1.7" fill="none" strokeLinecap="round" />
      <circle cx="10.5" cy="15" r="1.4" fill="#2E7D32" />
      <circle cx="29.5" cy="15" r="1.4" fill="#2E7D32" />
    </svg>
  );
}
