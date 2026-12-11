import React, { useState, useEffect } from 'react';
import styles from './styles.module.css';

const COOKIE_CONSENT_KEY = 'cookie-consent';

function updateAnalyticsConsent(granted: boolean): void {
  if (typeof window === 'undefined' || !window.gtag) return;
  window.gtag('consent', 'update', {
    analytics_storage: granted ? 'granted' : 'denied',
    ad_storage: 'denied',
    ad_user_data: 'denied',
    ad_personalization: 'denied',
  });
}

export default function CookieConsent(): React.JSX.Element | null {
  const [showBanner, setShowBanner] = useState(false);

  useEffect(() => {
    if (typeof window === 'undefined') return;

    try {
      const consent = localStorage.getItem(COOKIE_CONSENT_KEY);
      if (!consent) {
        setShowBanner(true);
      } else {
        updateAnalyticsConsent(consent === 'accepted');
      }
    } catch {
      // If localStorage is unavailable, keep default-denied state and show banner
      setShowBanner(true);
    }
  }, []);

  const handleAccept = () => {
    try {
      if (typeof window !== 'undefined') {
        localStorage.setItem(COOKIE_CONSENT_KEY, 'accepted');
      }
    } catch {
      // Ignore storage failures and still apply session consent
    }
    updateAnalyticsConsent(true);
    setShowBanner(false);
  };

  const handleDecline = () => {
    try {
      if (typeof window !== 'undefined') {
        localStorage.setItem(COOKIE_CONSENT_KEY, 'declined');
      }
    } catch {
      // Ignore storage failures and still apply session denial
    }
    updateAnalyticsConsent(false);
    setShowBanner(false);
  };

  if (!showBanner) {
    return null;
  }

  return (
    <div
      className={styles.cookieConsent}
      role="dialog"
      aria-label="Cookie notice"
    >
      <div className={styles.cookieConsentContent}>
        <div className={styles.cookieConsentText}>
          <strong>Cookie Notice</strong>
          <p>
            We use cookies and analytics to improve your experience on our site.
            This includes Google Analytics to understand how visitors interact with our documentation.
            {' '}
            <a
              href="https://policies.google.com/technologies/cookies"
              target="_blank"
              rel="noopener noreferrer"
              className={styles.cookieConsentLink}
            >
              Learn more about cookies
            </a>
          </p>
        </div>
        <div className={styles.cookieConsentButtons}>
          <button
            type="button"
            onClick={handleDecline}
            className={styles.cookieConsentButtonDecline}
            aria-label="Decline cookies"
          >
            Decline
          </button>
          <button
            type="button"
            onClick={handleAccept}
            className={styles.cookieConsentButtonAccept}
            aria-label="Accept cookies"
          >
            Accept
          </button>
        </div>
      </div>
    </div>
  );
}

// Extend Window interface for TypeScript
declare global {
  interface Window {
    gtag?: (...args: unknown[]) => void;
  }
}
