"""
RAG System with LangChain and Custom Groq LLM
Retrieves laptop data from Pinecone and generates answers using Groq
"""

import os
import requests
from typing import Optional, List
from pinecone import Pinecone
from langchain.llms.base import LLM
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class GroqLLM(LLM):
    """Custom LangChain wrapper for Groq's chat API with proper error handling"""

    api_key: str

    @property
    def _llm_type(self) -> str:
        return "groq"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        """Call Groq API with error handling"""
        try:
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            data = {
                "messages": [{"role": "user", "content": prompt}],
                "model": "llama-3.1-8b-instant",
                "temperature": 0.7,
                "max_tokens": 1024
            }
            
            response = requests.post(url, headers=headers, json=data, timeout=30)
            response.raise_for_status()
            
            result = response.json()
            return result["choices"][0]["message"]["content"]
            
        except requests.exceptions.RequestException as e:
            return f"❌ Network error calling Groq API: {e}"
        except KeyError as e:
            return f"❌ Unexpected response format from Groq API: {e}"
        except Exception as e:
            return f"❌ Error calling Groq API: {e}"

class LaptopRAGSystem:
    """RAG System for laptop recommendations"""
    
    def __init__(self):
        self.pinecone_client = None
        self.index = None
        self.llm = None
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize Pinecone and Groq LLM with error handling"""
        try:
            # Initialize Pinecone
            pinecone_key = os.environ.get('PINECONE_API_KEY')
            if not pinecone_key:
                raise ValueError("PINECONE_API_KEY not found in environment variables")
            
            self.pinecone_client = Pinecone(api_key=pinecone_key)
            
            # Connect to existing index
            index_name = "laptop-products"
            if not self.pinecone_client.has_index(index_name):
                raise ValueError(f"Index '{index_name}' not found. Run scrape_to_pinecone.py first.")
            
            self.index = self.pinecone_client.Index(index_name)
            print(f"✅ Connected to Pinecone index: {index_name}")
            
            # Initialize Groq LLM
            groq_key = os.environ.get('GROQ_API_KEY')
            if not groq_key:
                raise ValueError("GROQ_API_KEY not found in environment variables")
            
            self.llm = GroqLLM(api_key=groq_key)
            print("✅ Groq LLM initialized")
            
        except Exception as e:
            print(f"❌ Initialization error: {e}")
            raise
    
    def list_all_laptops(self) -> List[dict]:
        """List all laptops in the index for debugging"""
        try:
            print("📋 Fetching all laptops from index...")
            
            # Try to get all records with a broad search
            results = self.index.search(
                namespace="laptops",
                query={
                    "top_k": 50,
                    "inputs": {
                        'text': "laptop computer technology"
                    }
                },
                fields=["title", "price", "chunk_text", "category"]
            )
            
            # Extract hits from the result structure
            hits = results.get('result', {}).get('hits', [])
            print(f"📊 Found {len(hits)} records")
            
            laptops = []
            for i, hit in enumerate(hits, 1):
                fields = hit.get('fields', {})
                laptop_info = {
                    'title': fields.get('title', 'Unknown'),
                    'price': fields.get('price', 'Price unknown'),
                    'description': fields.get('chunk_text', ''),
                    'score': hit.get('_score', 0),
                    'category': fields.get('category', 'laptop')
                }
                laptops.append(laptop_info)
                print(f"{i}. {laptop_info['title']} - {laptop_info['price']}")
            
            return laptops
            
        except Exception as e:
            print(f"❌ Error listing laptops: {e}")
            return []
    
    def retrieve_relevant_laptops(self, query: str, top_k: int = 5) -> List[dict]:
        """Retrieve relevant laptops from Pinecone"""
        try:
            print(f"🔍 Searching for: '{query}' (top_k={top_k})")
            
            results = self.index.search(
                namespace="laptops",
                query={
                    "top_k": top_k,
                    "inputs": {
                        'text': query
                    }
                },
                fields=["title", "price", "chunk_text", "category"]
            )
            
            print(f"🔎 Raw search results: {results}")
            
            # Extract hits from the result structure
            hits = results.get('result', {}).get('hits', [])
            
            if not hits:
                print("❌ No hits found in search results")
                return []
            
            laptops = []
            for hit in hits:
                fields = hit.get('fields', {})
                laptop_info = {
                    'title': fields.get('title', 'Unknown'),
                    'price': fields.get('price', 'Price unknown'),
                    'description': fields.get('chunk_text', ''),
                    'score': hit.get('_score', 0),
                    'category': fields.get('category', 'laptop')
                }
                laptops.append(laptop_info)
                print(f"📱 Found: {laptop_info['title']} - {laptop_info['price']} (Score: {laptop_info['score']:.3f})")
            
            return laptops
            
        except Exception as e:
            print(f"❌ Error retrieving laptops: {e}")
            import traceback
            print(f"🔍 Full error trace: {traceback.format_exc()}")
            return []
    
    def generate_rag_response(self, user_question: str, top_k: int = 5) -> str:
        """Complete RAG pipeline: retrieve + generate"""
        try:
            print(f"\n🔍 Processing query: '{user_question}'")
            
            # Step 1: Retrieve relevant laptops
            relevant_laptops = self.retrieve_relevant_laptops(user_question, top_k)
            
            if not relevant_laptops:
                return "❌ No relevant laptops found for your query. Try a different search term."
            
            print(f"📦 Retrieved {len(relevant_laptops)} relevant laptops")
            
            # Step 2: Format context
            context_parts = []
            for i, laptop in enumerate(relevant_laptops, 1):
                context_part = f"""
Laptop {i}:
- Name: {laptop['title']}
- Price: {laptop['price']}
- Details: {laptop['description']}
- Relevance Score: {laptop['score']:.3f}
"""
                context_parts.append(context_part)
            
            context = "\n".join(context_parts)
            
            # Step 3: Create RAG prompt
            rag_prompt = f"""You are a helpful laptop recommendation assistant. Based on the laptop database below, answer the user's question accurately and helpfully.

LAPTOP DATABASE:
{context}

USER QUESTION: {user_question}

INSTRUCTIONS:
- Provide specific recommendations with laptop names and prices
- Explain why you recommend certain laptops
- If asking about specifications, be specific
- If asking about price ranges, mention exact prices
- Be helpful and informative
- IMPORTANT: Pay attention to laptop brands - ThinkPad models are Lenovo, Aspire models are Acer, Pavilion/ProBook are HP, Inspiron/XPS are Dell
- Only recommend laptops that match the user's brand request (if any)
- If user asks for a specific brand, only mention laptops from that brand

ANSWER:"""

            # Step 4: Generate response
            print("🤖 Generating response with Groq LLM...")
            response = self.llm._call(rag_prompt)
            
            return response
            
        except Exception as e:
            return f"❌ Error generating response: {e}"
    
    def interactive_chat(self):
        """Interactive chat interface"""
        print("\n" + "="*60)
        print("🤖 LAPTOP RECOMMENDATION RAG SYSTEM")
        print("="*60)
        print("Ask me anything about laptops! Type 'quit' to exit.")
        print("Examples:")
        print("- What's the best gaming laptop?")
        print("- Show me laptops under $700")
        print("- Which laptop has the most RAM?")
        print("- What ThinkPad models are available?")
        print("-" * 60)
        
        while True:
            try:
                user_input = input("\n💬 Your question: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("👋 Goodbye!")
                    break
                
                if not user_input:
                    print("Please enter a question.")
                    continue
                
                # Generate and display response
                response = self.generate_rag_response(user_input)
                print(f"\n🤖 Assistant: {response}")
                print("-" * 60)
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")

def demo_queries():
    """Run some demo queries"""
    try:
        rag_system = LaptopRAGSystem()
        
        demo_questions = [
            "What are the best gaming laptops available?",
            "Which laptop has the most RAM and what's the price?",
            "Show me laptops under $600 with their specifications",
            "What ThinkPad models are available and their prices?",
            "Which laptop is best for programming?"
        ]
        
        print("\n" + "="*60)
        print("🚀 DEMO: RAG SYSTEM RESPONSES")
        print("="*60)
        
        for i, question in enumerate(demo_questions, 1):
            print(f"\n📝 Demo Query {i}: {question}")
            print("-" * 40)
            
            response = rag_system.generate_rag_response(question)
            print(f"🤖 Response: {response}")
            print("="*60)
            
    except Exception as e:
        print(f"❌ Demo error: {e}")

def main():
    """Main function with menu"""
    try:
        print("🚀 Starting Laptop RAG System...")
        
        # Check if required data exists
        pc = Pinecone(api_key=os.environ.get('PINECONE_API_KEY'))
        if not pc.has_index("laptop-products"):
            print("❌ Laptop data not found in Pinecone.")
            print("Run 'python scrape_to_pinecone.py' first to scrape and store data.")
            return
        
        print("\nChoose an option:")
        print("1. Run demo queries")
        print("2. Interactive chat")
        print("3. Single query")
        print("4. Debug - List all laptops")
        
        choice = input("\nEnter choice (1-4): ").strip()
        
        if choice == "1":
            demo_queries()
        elif choice == "2":
            rag_system = LaptopRAGSystem()
            rag_system.interactive_chat()
        elif choice == "3":
            rag_system = LaptopRAGSystem()
            question = input("Enter your question: ").strip()
            if question:
                response = rag_system.generate_rag_response(question)
                print(f"\n🤖 Response: {response}")
        elif choice == "4":
            rag_system = LaptopRAGSystem()
            laptops = rag_system.list_all_laptops()
            if laptops:
                print(f"\n✅ Successfully retrieved {len(laptops)} laptops from the database")
            else:
                print("\n❌ No laptops found in database")
        else:
            print("Invalid choice.")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
