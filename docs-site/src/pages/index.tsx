import { type ReactNode, useEffect, useRef } from 'react';
import clsx from 'clsx';
import Link from '@docusaurus/Link';
import Layout from '@theme/Layout';
import Heading from '@theme/Heading';
import Head from '@docusaurus/Head';

import styles from './index.module.css';

// Hook for scroll-based entrance animations
function useScrollReveal(): React.RefObject<HTMLElement | null> {
  const ref = useRef<HTMLElement | null>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (typeof IntersectionObserver === 'undefined') {
      el.classList.add(styles.visible);
      return;
    }
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          el.classList.add(styles.visible);
          observer.unobserve(el);
        }
      },
      { threshold: 0.15 },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return ref;
}

// ===== All 8 Unit Types =====
const featuredUnits = [
  {
    name: 'Warrior',
    role: 'Frontline Fighter',
    gif: '/img/units/warrior_idle.gif',
    color: '#8b2942',
  },
  {
    name: 'Mage',
    role: 'Arcane Striker',
    gif: '/img/units/mage_idle.gif',
    color: '#4a148c',
  },
  {
    name: 'Cleric',
    role: 'Support Healer',
    gif: '/img/units/cleric_idle.gif',
    color: '#2d5a3d',
  },
  {
    name: 'Archer',
    role: 'Ranged Specialist',
    gif: '/img/units/archer_idle.gif',
    color: '#1e3a5f',
  },
  {
    name: 'Knight',
    role: 'Heavy Cavalry',
    gif: '/img/units/knight_idle.gif',
    color: '#5c5c5c',
  },
  {
    name: 'Rogue',
    role: 'Stealth Assassin',
    gif: '/img/units/rogue_idle.gif',
    color: '#2d2d2d',
  },
  {
    name: 'Sorcerer',
    role: 'Support Caster',
    gif: '/img/units/sorcerer_idle.gif',
    color: '#6a1b9a',
  },
  {
    name: 'Barbarian',
    role: 'Heavy Raider',
    gif: '/img/units/barbarian_idle.gif',
    color: '#9c4221',
  },
];

// ===== Map previews =====
const mapPreviews = [
  { src: '/img/maps/crossroads.png', name: 'Crossroads' },
  { src: '/img/maps/island_fortress.png', name: 'Island Fortress' },
  { src: '/img/maps/tower_rush.png', name: 'Tower Rush' },
  { src: '/img/maps/center_mountains.png', name: 'Center Mountains' },
];

// ===== SEO Structured Data =====
const structuredData = {
  '@context': 'https://schema.org',
  '@type': 'SoftwareApplication',
  name: 'Reinforce Tactics',
  applicationCategory: 'GameApplication',
  operatingSystem: 'Cross-platform',
  description: 'A turn-based strategy game environment for reinforcement learning research. Benchmark AI models on tactical reasoning and strategic planning.',
  offers: {
    '@type': 'Offer',
    price: '0',
    priceCurrency: 'USD',
  },
  author: {
    '@type': 'Organization',
    name: 'Reinforce Tactics',
    url: 'https://reinforcetactics.com',
  },
  keywords: 'reinforcement learning, AI benchmark, turn-based strategy, tactical AI, game AI, Gymnasium environment',
};

// ===== Hero Section =====
function HeroSection(): ReactNode {
  return (
    <header className={styles.heroBanner}>
      <div className={styles.heroGrid}>
        <div className={styles.heroText}>
          <span className={styles.heroBadge}>Open Source</span>
          <Heading as="h1" className={styles.heroTitle}>
            Tactical AI<br />
            <span className={styles.heroTitleAccent}>Benchmark</span>
          </Heading>
          <p className={styles.heroSubtitle}>
            Train and evaluate RL agents on turn-based tactical combat.
            Compare models head-to-head in competitive tournaments.
          </p>
          <div className={styles.heroButtons}>
            <Link
              className={styles.btnPrimary}
              to="/docs/">
              Get Started
            </Link>
            <Link
              className={styles.btnSecondary}
              to="https://github.com/kuds/reinforce-tactics">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/></svg>
              GitHub
            </Link>
          </div>
        </div>
        <div className={styles.heroTerminal}>
          <div className={styles.terminalBar}>
            <span className={styles.terminalDot} style={{background: '#ff5f56'}} />
            <span className={styles.terminalDot} style={{background: '#ffbd2e'}} />
            <span className={styles.terminalDot} style={{background: '#27c93f'}} />
            <span className={styles.terminalTitle}>terminal</span>
          </div>
          <div className={styles.terminalBody}>
            <code>
              <span className={styles.terminalPrompt}>$</span>{' '}
              <span className={styles.terminalCmd}>pip install</span> .
              {'\n\n'}
              <span className={styles.terminalPrompt}>$</span>{' '}
              <span className={styles.terminalCmd}>python3</span> scripts/tournament.py \{'\n'}
              {'  '}--maps maps/1v1/crossroads.csv \{'\n'}
              {'  '}--games-per-side 5
              {'\n\n'}
              <span className={styles.terminalOutput}>
                {'Round-robin tournament complete\n'}
                {'───────────────────────────────\n'}
                {'  #1  MasterBot         ELO 1683\n'}
                {'  #2  AdvancedBot       ELO 1657\n'}
                {'  #3  MediumBot         ELO 1414\n'}
              </span>
            </code>
          </div>
        </div>
      </div>
    </header>
  );
}

// ===== Value Props Section =====
function ValuePropsSection(): ReactNode {
  const ref = useScrollReveal();
  return (
    <section ref={ref} className={clsx(styles.valueProps, styles.scrollReveal)}>
      <div className="container">
        <div className={styles.valueGrid}>
          <div className={styles.valueCard}>
            <div className={styles.valueIcon}>
              <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>
            </div>
            <h3>Scripted Opponents</h3>
            <p>Benchmark your models against Beginner, Medium, Advanced and Master scripted bots on strategic reasoning, spatial awareness, and multi-step planning.</p>
          </div>
          <div className={styles.valueCard}>
            <div className={styles.valueIcon}>
              <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
            </div>
            <h3>RL Training</h3>
            <p>Full Gymnasium environment with multi-discrete action space, configurable reward shaping, and headless mode for fast training.</p>
          </div>
          <div className={styles.valueCard}>
            <div className={styles.valueIcon}>
              <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M6 9H4.5a2.5 2.5 0 0 1 0-5C7 4 9 7 12 7s5-3 7.5-3a2.5 2.5 0 0 1 0 5H18"/><path d="M18 15h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M6 15H4.5a2.5 2.5 0 0 1 0-5H6"/><line x1="6" y1="9" x2="6" y2="15"/><line x1="18" y1="9" x2="18" y2="15"/><path d="M6 15a6 6 0 0 0 12 0"/></svg>
            </div>
            <h3>Tournaments</h3>
            <p>Automated round-robin tournaments with ELO ratings, replay recording, and detailed performance analytics.</p>
          </div>
        </div>
      </div>
    </section>
  );
}

// ===== Map Gallery Section =====
function MapGallerySection(): ReactNode {
  const ref = useScrollReveal();
  return (
    <section ref={ref} className={clsx(styles.mapSection, styles.scrollReveal)}>
      <div className="container">
        <Heading as="h2" className={styles.sectionTitle}>
          Diverse Tactical Maps
        </Heading>
        <p className={styles.sectionSubtitle}>
          New Game offers 18 maps across 1v1, 1v1v1, and 2v2. Load Game adds seven more battlefields and a Skirmish variant with armies already deployed.
        </p>
        <div className={styles.mapGrid}>
          {mapPreviews.map((map) => (
            <div key={map.name} className={styles.mapCard}>
              <img src={map.src} alt={map.name} loading="lazy" />
              <span className={styles.mapLabel}>{map.name}</span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

// ===== Units Strip Section =====
function UnitsStripSection(): ReactNode {
  const ref = useScrollReveal();
  return (
    <section ref={ref} className={clsx(styles.unitsSection, styles.scrollReveal)}>
      <div className="container">
        <Heading as="h2" className={styles.sectionTitle}>
          8 Unique Unit Types
        </Heading>
        <p className={styles.sectionSubtitle}>
          Each unit has distinct stats, abilities, and roles — creating a rich decision space
          for AI agents to master.
        </p>
        <div className={styles.unitsStrip}>
          {featuredUnits.map((unit) => (
            <div key={unit.name} className={styles.unitChip}>
              <div
                className={styles.unitChipIcon}
                style={{ borderColor: unit.color }}
              >
                <img
                  src={unit.gif}
                  alt={unit.name}
                  className={styles.unitGif}
                  loading="lazy"
                />
              </div>
              <span className={styles.unitChipName}>{unit.name}</span>
              <span className={styles.unitChipRole}>{unit.role}</span>
            </div>
          ))}
        </div>
        <div className={styles.unitsCta}>
          <Link to="/docs/game-mechanics" className={styles.linkArrow}>
            View all units and mechanics &rarr;
          </Link>
        </div>
      </div>
    </section>
  );
}

// ===== How It Works Section =====
function HowItWorksSection(): ReactNode {
  const ref = useScrollReveal();
  return (
    <section ref={ref} className={clsx(styles.howSection, styles.scrollReveal)}>
      <div className="container">
        <Heading as="h2" className={styles.sectionTitle}>
          How It Works
        </Heading>
        <div className={styles.stepsGrid}>
          <div className={styles.step}>
            <div className={styles.stepNumber}>1</div>
            <span className={styles.stepConnector} />
            <h3>Install</h3>
            <p>Clone the repo and install via pip with optional GUI and cloud extras. Works on Python 3.11–3.13.</p>
            <code className={styles.stepCode}>pip install &quot;.[gui]&quot;</code>
          </div>
          <div className={styles.step}>
            <div className={styles.stepNumber}>2</div>
            <span className={styles.stepConnector} />
            <h3>Configure</h3>
            <p>Drop trained models into models/, or benchmark built-in scripted bots.</p>
            <code className={styles.stepCode}>--maps maps/1v1/crossroads.csv</code>
          </div>
          <div className={styles.step}>
            <div className={styles.stepNumber}>3</div>
            <h3>Compete</h3>
            <p>Run tournaments, compare ELO ratings, analyze replays, and iterate on your models.</p>
            <code className={styles.stepCode}>python3 scripts/tournament.py</code>
          </div>
        </div>
      </div>
    </section>
  );
}

// ===== Features Grid (compact) =====
function FeaturesSection(): ReactNode {
  const ref = useScrollReveal();
  return (
    <section ref={ref} className={clsx(styles.featuresSection, styles.scrollReveal)}>
      <div className="container">
        <Heading as="h2" className={styles.sectionTitle}>
          Built for AI Research
        </Heading>
        <div className={styles.featuresGrid}>
          <div className={styles.featureItem}>
            <div className={styles.featureIcon}>
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><rect x="2" y="3" width="20" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/></svg>
            </div>
            <h4>Gymnasium Compatible</h4>
            <p>Standard RL interface with observation and action spaces, reward shaping, and episode management.</p>
          </div>
          <div className={styles.featureItem}>
            <div className={styles.featureIcon}>
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
            </div>
            <h4>Multi-Player &amp; Self-Play</h4>
            <p>Play 1v1, 1v1v1 free-for-all, and 2v2 team maps, or train RL agents with self-play opponent pools and curriculum bridges.</p>
          </div>
          <div className={styles.featureItem}>
            <div className={styles.featureIcon}>
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
            </div>
            <h4>Replay &amp; Analysis</h4>
            <p>Record battles, export to video, and analyze decision patterns for model interpretability.</p>
          </div>
          <div className={styles.featureItem}>
            <div className={styles.featureIcon}>
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>
            </div>
            <h4>Extensible Architecture</h4>
            <p>Add custom units, maps, reward functions, and AI agents with a clean Python API.</p>
          </div>
          <div className={styles.featureItem}>
            <div className={styles.featureIcon}>
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
            </div>
            <h4>Multiple AI Backends</h4>
            <p>Scripted bots, Stable-Baselines3 and Feudal RL checkpoints, and AlphaZero with MCTS play in the same tournaments.</p>
          </div>
          <div className={styles.featureItem}>
            <div className={styles.featureIcon}>
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/></svg>
            </div>
            <h4>Docker Tournaments</h4>
            <p>Containerized tournament runner for reproducible benchmarks at scale.</p>
          </div>
        </div>
      </div>
    </section>
  );
}

// ===== CTA Section =====
function CTASection(): ReactNode {
  return (
    <section className={styles.ctaSection}>
      <div className={styles.ctaContent}>
        <Heading as="h2" className={styles.ctaTitle}>
          Ready to benchmark your AI?
        </Heading>
        <p className={styles.ctaText}>
          Open source and ready for research. Clone the repo and run your first tournament in minutes.
        </p>
        <div className={styles.ctaButtons}>
          <Link className={styles.btnPrimary} to="/docs/">
            Read the Docs
          </Link>
          <Link className={styles.btnSecondary} to="https://github.com/kuds/reinforce-tactics">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/></svg>
            Star on GitHub
          </Link>
        </div>
      </div>
    </section>
  );
}

// ===== Main Page Component =====
export default function Home(): ReactNode {
  return (
    <Layout
      title="Reinforcement Learning Benchmark for Tactical AI"
      description="Open-source turn-based strategy environment for AI research, reinforcement learning, and model benchmarking.">
      <Head>
        <meta name="keywords" content="reinforcement learning, AI benchmark, strategic reasoning, tactical AI, game AI, Gymnasium environment, turn-based strategy, AI research, machine learning" />
        <meta name="author" content="Reinforce Tactics" />
        <meta property="og:type" content="website" />
        <meta property="og:site_name" content="Reinforce Tactics" />
        <meta name="twitter:card" content="summary_large_image" />
        <script type="application/ld+json">
          {JSON.stringify(structuredData)}
        </script>
      </Head>
      <HeroSection />
      <main>
        <ValuePropsSection />
        <MapGallerySection />
        <UnitsStripSection />
        <HowItWorksSection />
        <FeaturesSection />
        <CTASection />
      </main>
    </Layout>
  );
}
