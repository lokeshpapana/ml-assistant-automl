/* ==========================================================================
   AI Thinking Animation Manager
   Shows visual feedback when AI is processing
   ========================================================================== */

class AIThinkingAnimation {
  constructor() {
    this.activeAnimations = new Map();
  }

  /**
   * Show thinking animation in a container
   * @param {string|HTMLElement} container - Container element or ID
   * @param {object} options - Animation options
   * @returns {string} - Animation ID for removal
   */
  show(container, options = {}) {
    const element = typeof container === 'string' ? document.getElementById(container) : container;
    if (!element) return null;

    const opts = {
      type: options.type || 'dots', // 'dots', 'spinner', 'wave', 'typing', 'particles'
      message: options.message || 'AI is thinking',
      position: options.position || 'append', // 'append', 'prepend', 'replace'
      icon: options.icon !== false, // Show icon by default
      ...options
    };

    const animId = `thinking-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    const thinkingEl = this._createThinkingElement(opts, animId);

    // Insert based on position
    if (opts.position === 'replace') {
      element.innerHTML = '';
      element.appendChild(thinkingEl);
    } else if (opts.position === 'prepend') {
      element.insertBefore(thinkingEl, element.firstChild);
    } else {
      element.appendChild(thinkingEl);
    }

    this.activeAnimations.set(animId, { element: thinkingEl, container: element });
    return animId;
  }

  /**
   * Remove thinking animation
   * @param {string} animId - Animation ID returned from show()
   */
  hide(animId) {
    const anim = this.activeAnimations.get(animId);
    if (anim && anim.element && anim.element.parentNode) {
      anim.element.remove();
    }
    this.activeAnimations.delete(animId);
  }

  /**
   * Remove all thinking animations
   */
  hideAll() {
    this.activeAnimations.forEach((anim, id) => {
      if (anim.element && anim.element.parentNode) {
        anim.element.remove();
      }
    });
    this.activeAnimations.clear();
  }

  /**
   * Create thinking animation element
   * @private
   */
  _createThinkingElement(opts, animId) {
    const wrapper = document.createElement('div');
    wrapper.className = 'ai-thinking';
    wrapper.setAttribute('data-anim-id', animId);

    if (opts.icon) {
      const icon = document.createElement('div');
      icon.className = 'ai-thinking-icon';
      wrapper.appendChild(icon);
    }

    if (opts.message) {
      const text = document.createElement('span');
      text.textContent = opts.message;
      wrapper.appendChild(text);
    }

    // Add animation based on type
    const animElement = this._createAnimation(opts.type);
    wrapper.appendChild(animElement);

    return wrapper;
  }

  /**
   * Create specific animation type
   * @private
   */
  _createAnimation(type) {
    const container = document.createElement('div');

    switch (type) {
      case 'dots':
        container.className = 'ai-thinking-dots';
        for (let i = 0; i < 3; i++) {
          const dot = document.createElement('div');
          dot.className = 'ai-thinking-dot';
          container.appendChild(dot);
        }
        break;

      case 'spinner':
        container.className = 'ai-thinking-spinner';
        break;

      case 'wave':
        container.className = 'ai-thinking-wave';
        for (let i = 0; i < 5; i++) {
          const bar = document.createElement('div');
          bar.className = 'ai-thinking-wave-bar';
          container.appendChild(bar);
        }
        break;

      case 'typing':
        container.className = 'ai-thinking-typing';
        for (let i = 0; i < 3; i++) {
          const dot = document.createElement('div');
          dot.className = 'ai-thinking-typing-dot';
          container.appendChild(dot);
        }
        break;

      case 'particles':
        container.className = 'ai-thinking-particles';
        for (let i = 0; i < 3; i++) {
          const particle = document.createElement('div');
          particle.className = 'ai-thinking-particle';
          container.appendChild(particle);
        }
        break;

      default:
        // Default to dots
        container.className = 'ai-thinking-dots';
        for (let i = 0; i < 3; i++) {
          const dot = document.createElement('div');
          dot.className = 'ai-thinking-dot';
          container.appendChild(dot);
        }
    }

    return container;
  }

  /**
   * Show thinking inline in a message thread
   * @param {HTMLElement} messageContainer - Message container
   * @param {string} agentName - Name of the agent
   * @returns {string} - Animation ID
   */
  showInChat(messageContainer, agentName = 'AI') {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'chat-message agent-message thinking';
    msgDiv.style.cssText = 'padding: 12px 16px; margin: 8px 0;';

    const header = document.createElement('div');
    header.style.cssText = 'font-weight: 600; font-size: 13px; margin-bottom: 6px; color: var(--accent);';
    header.textContent = agentName;
    msgDiv.appendChild(header);

    const content = document.createElement('div');
    content.className = 'ai-thinking-typing';
    for (let i = 0; i < 3; i++) {
      const dot = document.createElement('div');
      dot.className = 'ai-thinking-typing-dot';
      content.appendChild(dot);
    }
    msgDiv.appendChild(content);

    messageContainer.appendChild(msgDiv);

    // Scroll to bottom
    if (messageContainer.scrollHeight > messageContainer.clientHeight) {
      messageContainer.scrollTop = messageContainer.scrollHeight;
    }

    const animId = `chat-thinking-${Date.now()}`;
    this.activeAnimations.set(animId, { element: msgDiv, container: messageContainer });
    return animId;
  }

  /**
   * Replace thinking animation with actual message
   * @param {string} animId - Animation ID
   * @param {string} message - Actual message text
   * @param {string} agentName - Agent name
   */
  replaceWithMessage(animId, message, agentName = 'AI') {
    const anim = this.activeAnimations.get(animId);
    if (!anim || !anim.element) return;

    const msgDiv = anim.element;
    msgDiv.className = 'chat-message agent-message';

    // Update content
    const content = msgDiv.querySelector('.ai-thinking-typing');
    if (content) {
      content.className = '';
      content.innerHTML = '';
      content.textContent = message;
    }

    this.activeAnimations.delete(animId);
  }
}

// Global instance
window.aiThinking = new AIThinkingAnimation();

// Helper functions for common use cases
window.showAIThinking = (container, message) => {
  return window.aiThinking.show(container, { message });
};

window.hideAIThinking = (animId) => {
  window.aiThinking.hide(animId);
};

window.showChatThinking = (messageContainer, agentName) => {
  return window.aiThinking.showInChat(messageContainer, agentName);
};

window.replaceChatThinking = (animId, message, agentName) => {
  window.aiThinking.replaceWithMessage(animId, message, agentName);
};

// Auto-inject thinking animation when WebSocket is waiting for response
if (typeof window.WS_HANDLERS === 'undefined') {
  window.WS_HANDLERS = {};
}

// Hook into WebSocket message sending
window.WS_HANDLERS.beforeSend = function(message) {
  // If sending a chat message, show thinking animation
  if (message.event === 'chat' || message.type === 'chat') {
    const chatContainer = document.getElementById('chatMessages') ||
                         document.querySelector('.chat-messages') ||
                         document.querySelector('[data-chat-container]');

    if (chatContainer) {
      // Store animation ID globally so we can hide it when response arrives
      window._currentChatThinking = showChatThinking(chatContainer, 'AI');
    }
  }

  // If starting a run, show thinking in status area
  if (message.event === 'start' || message.type === 'start') {
    const statusEl = document.getElementById('runStatus') ||
                    document.querySelector('.run-status');

    if (statusEl) {
      window._currentRunThinking = showAIThinking(statusEl, 'Starting training...');
    }
  }
};

// Hook into WebSocket message receiving
window.WS_HANDLERS.onMessage = function(message) {
  // Hide chat thinking when agent responds
  if (message.type === 'agent_message' && window._currentChatThinking) {
    // Replace thinking with actual message
    if (message.text) {
      replaceChatThinking(
        window._currentChatThinking,
        message.text,
        message.agent ? message.agent.charAt(0).toUpperCase() + message.agent.slice(1) : 'AI'
      );
    } else {
      hideAIThinking(window._currentChatThinking);
    }
    window._currentChatThinking = null;
  }

  // Hide run thinking when training starts
  if ((message.type === 'run_started' || message.type === 'data_loading') && window._currentRunThinking) {
    hideAIThinking(window._currentRunThinking);
    window._currentRunThinking = null;
  }
};

console.log('[AI Thinking] Animation system loaded');
