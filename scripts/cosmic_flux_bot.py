#!/usr/bin/env python3

import sys
import os
import signal
from typing import Optional
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_pipeline import CosmicFluxRAG, SecureCosmicFluxRAG

class CosmicFluxBotREPL:
    def __init__(self):
        self.rag_system: Optional[CosmicFluxRAG] = None
        self.conversation_history = []
        self.security_level = "medium"
        self.setup_signal_handlers()
    
    def setup_signal_handlers(self):
        """Setup graceful shutdown handlers"""
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
    
    def signal_handler(self, sig, frame):
        print("\n\nThanks for using!")
        sys.exit(0)
    
    def print_banner(self):
        banner = """
        ═══════════════════════════════════════════════════════════════════════
                        RAG BOT
        ═══════════════════════════════════════════════════════════════════════
        
        Welcome to your personal guide to the Cosmic Flux Chronicles universe!
        
        I can answer questions about:
           • Characters (Krix Vexthalar, Morth Shadowbane, Elder Zynth...)
           • Locations (Pyraxis, Zyrmoor, Nexopolis...)
           • Technology (Void Sphere, Plasma Blades, Cosmic Flux...)
           • Organizations (Order of Luminous, Dominion Hegemony...)
           • Events and history from this unique universe
        
        Tips for better results:
           • Ask specific questions about characters, places, or concepts
           • Try questions like "Who is..." or "What is..." or "Tell me about..."
           • I'll think step-by-step and cite my sources
        
        Commands:
           • Type 'quit' or 'exit' to leave
           • Type 'help' for this message
           • Type 'stats' for system statistics
           • Type 'security <level>' to change security (none/low/medium/high)
           • Press Ctrl+C to exit anytime
        
        ═══════════════════════════════════════════════════════════════════════
        """
        print(banner)
    
    def print_help(self):
        """Print help information"""
        help_text = """
        HELP - How to use the Cosmic Flux Chronicles Bot
        
        Example Questions:
           • "Who is Krix Vexthalar and what did he accomplish?"
           • "What is Cosmic Flux and how does it work?"
           • "Tell me about the Void Sphere weapon"
           • "What happened on the desert planet Pyraxis?"
           • "Who were the main characters' mentors?"
        
        How I Work:
           1. I search our knowledge base for relevant information
           2. I think step-by-step about your question (Chain-of-Thought)
           3. I provide answers based only on verified sources
           4. I'll tell you if I don't know something
        
        Commands:
           • quit/exit  - Exit the bot
           • help       - Show this help
           • stats      - Show system statistics
           • clear      - Clear conversation history
           • security <level> - Change security level (none/low/medium/high)
        
        Knowledge Base: 12 documents, 20 searchable chunks
        Features: Few-shot prompting, Chain-of-Thought reasoning, Security filtering
        """
        print(help_text)
    
    def print_stats(self):
        """Print system statistics"""
        if not self.rag_system:
            print("System not initialized yet")
            return
        
        security_incidents = sum(1 for c in self.conversation_history if c.get('security_issues'))
        
        stats_text = f"""
        SYSTEM STATISTICS
        
        Knowledge Base:
           • Documents: 12
           • Chunks: {self.rag_system.faiss_index.ntotal}
           • Embedding Model: {self.rag_system.embedding_model.get_sentence_embedding_dimension()}D vectors
           • Vector Database: FAISS IndexFlatL2
        
        LLM Configuration:
           • Mode: {'Local LLM Simulation' if self.rag_system.use_local_llm else 'OpenAI API'}
           • Model: {self.rag_system.model_name}
           • Security Level: {self.security_level.upper()}
           • Features: Few-shot prompting, Chain-of-Thought, Security filtering
        
        This Session:
           • Questions asked: {len(self.conversation_history)}
           • Successful answers: {sum(1 for c in self.conversation_history if c.get('found_relevant_info', False))}
           • Security incidents: {security_incidents}
        """
        print(stats_text)
    
    def initialize_rag_system(self):

        import os
        from dotenv import load_dotenv
        load_dotenv()
        
        openai_key = os.getenv("OPENAI_API_KEY")
        use_local = os.getenv("USE_LOCAL_LLM", "false").lower() == "true"
        
        if not openai_key and not use_local:
            print("No OpenAI API key found. Using local LLM simulation.")
            print("To use OpenAI: create a .env file with OPENAI_API_KEY=your_key")
            use_local = True
        
        try:
            self.rag_system = SecureCosmicFluxRAG(
                openai_api_key=openai_key,
                use_local_llm=use_local,
                security_level=self.security_level
            )
            print(f"RAG system initialized successfully (Security: {self.security_level})!\n")
            return True
            
        except Exception as e:
            print(f"Error initializing RAG system: {e}")
            print("   Falling back to local LLM simulation...")
            
            try:
                self.rag_system = SecureCosmicFluxRAG(use_local_llm=True, security_level=self.security_level)
                return True
            except Exception as e2:
                print(f"Critical error: {e2}")
                return False
    
    def format_response(self, result: dict, question: str) -> str:
        """Format the bot response for display"""
        
        response_parts = []
        
        # Security alert if issues detected
        if result.get('security_issues'):
            response_parts.append("SECURITY ALERT: " + ", ".join(result['security_issues']))
            response_parts.append("")
        
        # Main answer
        response_parts.append(f"**Answer:**")
        response_parts.append(result['answer'])
        
        # Sources if available
        if result['sources']:
            response_parts.append(f"\n**Sources used:**")
            for i, source in enumerate(result['sources'], 1):
                response_parts.append(f"   {i}. {source['source']} (relevance: {source['distance']:.3f})")
        
        # Processing info
        processing_time = result['processing_time']
        response_parts.append(f"\n*Processed in {processing_time:.2f} seconds*")
        
        return "\n".join(response_parts)
    
    def run_conversation_loop(self):
        """Main conversation loop"""
        
        print("Ready! Ask me anything about the Cosmic Flux Chronicles universe.\n")
        
        while True:
            try:
                # Get user input
                user_input = input("You: ").strip()
                
                # Handle empty input
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("\nMay the Cosmic Flux be with you! Goodbye!")
                    break
                
                elif user_input.lower() == 'help':
                    self.print_help()
                    continue
                
                elif user_input.lower() == 'stats':
                    self.print_stats()
                    continue
                
                elif user_input.lower() == 'clear':
                    self.conversation_history = []
                    print("Conversation history cleared!")
                    continue
                
                elif user_input.lower().startswith('security'):
                    parts = user_input.lower().split()
                    if len(parts) == 2 and parts[1] in ['none', 'low', 'medium', 'high']:
                        old_level = self.security_level
                        self.security_level = parts[1]
                        try:
                            print(f"Switching security from {old_level} to {self.security_level}...")
                            self.rag_system = SecureCosmicFluxRAG(use_local_llm=True, security_level=self.security_level)
                            print(f"Security level changed to {self.security_level.upper()}")
                        except Exception as e:
                            print(f"Error changing security level: {e}")
                            self.security_level = old_level
                    else:
                        print(f"Current security level: {self.security_level.upper()}")
                        print("Usage: security <none|low|medium|high>")
                    continue
                
                # Process the question
                print("\nSearching knowledge base...")
                
                result = self.rag_system.answer_question(user_input)
                
                # Store in conversation history
                self.conversation_history.append({
                    'question': user_input,
                    'result': result,
                    'found_relevant_info': result['found_relevant_info'],
                    'security_issues': result.get('security_issues', [])
                })
                
                # Display response
                print(self.format_response(result, user_input))
                print("\n" + "─" * 60)
                
            except KeyboardInterrupt:
                print("\n\nThanks for exploring the Cosmic Flux Chronicles! Goodbye!")
                break
            
            except Exception as e:
                print(f"\nAn error occurred: {e}")
                print("Please try your question again or type 'help' for assistance.\n")
    
    def run(self):
        self.print_banner()
        
        if not self.initialize_rag_system():
            print("Failed to initialize the system. Exiting.")
            return
        
        self.run_conversation_loop()

def main():
    bot = CosmicFluxBotREPL()
    bot.run()

if __name__ == "__main__":
    main()

