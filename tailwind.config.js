/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: {
          950: '#050712',
          900: '#0B1020',
          800: '#111A33',
        },
        aurora: {
          50: '#eef2ff',
          100: '#e0e7ff',
          200: '#c7d2fe',
          300: '#a5b4fc',
          400: '#818cf8',
          500: '#6366f1',
          600: '#4f46e5',
          700: '#4338ca',
          800: '#3730a3',
          900: '#312e81',
        },
        neon: {
          pink: '#ff4fd8',
          cyan: '#2ee9ff',
          lime: '#7CFF6B',
          amber: '#ffcc66',
        },
      },
      backgroundImage: {
        'aurora': 'radial-gradient(1200px circle at 10% 10%, rgba(99,102,241,0.35), transparent 45%), radial-gradient(900px circle at 90% 20%, rgba(255,79,216,0.25), transparent 40%), radial-gradient(900px circle at 20% 90%, rgba(46,233,255,0.20), transparent 45%), radial-gradient(1200px circle at 85% 85%, rgba(124,255,107,0.12), transparent 45%)',
        'glass': 'linear-gradient(180deg, rgba(255,255,255,0.10), rgba(255,255,255,0.06))',
        'shimmer': 'linear-gradient(90deg, rgba(255,255,255,0.06), rgba(255,255,255,0.14), rgba(255,255,255,0.06))',
      },
      boxShadow: {
        glow: '0 0 0 1px rgba(255,255,255,0.10), 0 20px 50px rgba(0,0,0,0.55)',
        glowSm: '0 0 0 1px rgba(255,255,255,0.10), 0 10px 30px rgba(0,0,0,0.45)',
      },
      keyframes: {
        floaty: {
          '0%, 100%': { transform: 'translateY(0px)' },
          '50%': { transform: 'translateY(-8px)' },
        },
        shimmer: {
          '0%': { backgroundPosition: '-200% 0' },
          '100%': { backgroundPosition: '200% 0' },
        },
      },
      animation: {
        floaty: 'floaty 7s ease-in-out infinite',
        shimmer: 'shimmer 2.2s linear infinite',
      },
    },
  },
  plugins: [],
};
