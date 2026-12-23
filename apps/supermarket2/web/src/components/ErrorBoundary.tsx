import { Component, type ReactNode } from 'react'

// A page that fails to draw keeps the menu and offers a way out, instead of a blank screen.
export default class ErrorBoundary extends Component<{ children: ReactNode }, { message: string | null }> {
  state = { message: null as string | null }

  static getDerivedStateFromError(error: Error) {
    return { message: error.message }
  }

  render() {
    if (this.state.message === null) return this.props.children
    return (
      <div className="notice error" role="alert">
        <p><strong>This page couldn't be drawn.</strong> {this.state.message}</p>
        <button type="button" className="secondary" onClick={() => window.location.reload()}>Reload the page</button>
      </div>
    )
  }
}
