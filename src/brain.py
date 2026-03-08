"""Brain module using Anthropic Claude with dynamic model routing."""

import anthropic

# Quick classifier prompt — runs on haiku to pick the right model
ROUTER_PROMPT = """You route user messages to the right AI model. Respond with ONLY one word:

QUICK — casual chat, greetings, simple questions, yes/no, small talk, how are you, what's up
THINK — stories, explanations, creative writing, advice, recipes, comparisons, summaries
DEEP — complex analysis, coding, math, multi-step reasoning, deep technical questions, philosophical debates

User message: {text}

Route:"""


class ClaudeBrain:
    """Conversation engine powered by Claude with dynamic model routing."""
    
    def __init__(self, config: dict):
        brain_cfg = config["brain"]
        
        # Model tiers
        models = brain_cfg.get("models", {})
        self.model_quick = models.get("quick", "claude-4-5-haiku-20250414")
        self.model_think = models.get("think", "claude-sonnet-4-20250514")
        self.model_deep = models.get("deep", "claude-opus-4-6")
        
        # Fallback for old config with single model
        if not models and brain_cfg.get("model"):
            self.model_quick = brain_cfg["model"]
            self.model_think = brain_cfg["model"]
            self.model_deep = brain_cfg["model"]
        
        self.max_tokens = brain_cfg.get("max_tokens", 300)
        self.system_prompt = brain_cfg.get("system_prompt", "You are a helpful voice assistant.")
        self.api_key = brain_cfg.get("api_key")
        
        self.client = None
        self.conversation: list[dict] = []
    
    def load(self):
        """Initialize the Anthropic client."""
        print("🧠 Initializing Claude brain...")
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.conversation = []
        print(f"✅ Brain ready (quick={self.model_quick}, think={self.model_think}, deep={self.model_deep})")
    
    def _route(self, user_text: str) -> str:
        """Pick the right model tier based on the message."""
        try:
            resp = self.client.messages.create(
                model=self.model_quick,
                max_tokens=5,
                messages=[{"role": "user", "content": ROUTER_PROMPT.format(text=user_text)}]
            )
            route = resp.content[0].text.strip().upper()
            if route in ("QUICK", "THINK", "DEEP"):
                return route
        except Exception:
            pass
        return "QUICK"
    
    def _get_model(self, route: str) -> str:
        if route == "DEEP":
            return self.model_deep
        elif route == "THINK":
            return self.model_think
        return self.model_quick
    
    def _needs_routing(self) -> bool:
        """Only run router if models differ across tiers."""
        return not (self.model_quick == self.model_think == self.model_deep)
    
    def think(self, user_text: str) -> str:
        """Process user input — routes to appropriate model."""
        if self.client is None:
            raise RuntimeError("Brain not initialized. Call load() first.")
        
        if self._needs_routing():
            route = self._route(user_text)
            model = self._get_model(route)
            print(f"🧠 Route: {route} → {model}", flush=True)
        else:
            model = self.model_quick
        
        self.conversation.append({"role": "user", "content": user_text})
        
        response = self.client.messages.create(
            model=model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=self.conversation
        )
        
        assistant_text = response.content[0].text
        self.conversation.append({"role": "assistant", "content": assistant_text})
        
        if len(self.conversation) > 40:
            self.conversation = self.conversation[-40:]
        
        return assistant_text

    def think_stream(self, user_text: str):
        """Stream response token by token with dynamic model routing."""
        if self.client is None:
            raise RuntimeError("Brain not initialized. Call load() first.")
        
        if self._needs_routing():
            route = self._route(user_text)
            model = self._get_model(route)
            print(f"🧠 Route: {route} → {model}", flush=True)
        else:
            model = self.model_quick
        
        self.conversation.append({"role": "user", "content": user_text})
        
        full_text = ""
        with self.client.messages.stream(
            model=model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=self.conversation
        ) as stream:
            for text in stream.text_stream:
                full_text += text
                yield text
        
        self.conversation.append({"role": "assistant", "content": full_text})
        
        if len(self.conversation) > 40:
            self.conversation = self.conversation[-40:]
    
    def reset(self):
        """Clear conversation history."""
        self.conversation = []
