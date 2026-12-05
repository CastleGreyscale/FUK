/**
 * TabErrorBoundary — keeps one tab's render error from blanking the app.
 *
 * Each tab renders its own footer, and the footer holds the tab switcher, so
 * an uncaught error in a tab used to leave no way out: a project that reopened
 * straight into the broken state (a restored result, say) crashed on every
 * load until a new project was started. This shows the error and offers the
 * two ways back: clear the tab's restored result and retry, or switch tab.
 */

import { Component } from 'react';
import { AlertCircle } from './Icons';

export default class TabErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, info) {
    console.error(`[TabErrorBoundary] ${this.props.tabName} tab crashed:`, error, info?.componentStack);
  }

  reset = () => {
    this.props.onResetTab?.();
    this.setState({ error: null });
  };

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    const { tabName, onSwitchTab } = this.props;
    return (
      <div className="fuk-card fuk-tab-error">
        <div className="fuk-alert fuk-alert--error fuk-mb-3">
          <AlertCircle className="fuk-alert-icon" />
          <span className="fuk-alert-text">
            The {tabName} tab hit an error and couldn't display: {String(error?.message || error)}
          </span>
        </div>
        <p className="fuk-help-text fuk-mb-3">
          This is usually a saved result from an earlier run (for example one that failed
          partway). Clearing it only resets what this tab shows on open; your files and
          history are untouched.
        </p>
        <div className="fuk-tab-error__actions">
          <button className="fuk-btn fuk-btn-primary" onClick={this.reset}>
            Clear this tab's saved result and retry
          </button>
          {tabName !== 'image' && (
            <button className="fuk-btn fuk-btn-secondary" onClick={() => onSwitchTab?.('image')}>
              Go to the Image tab
            </button>
          )}
        </div>
      </div>
    );
  }
}
