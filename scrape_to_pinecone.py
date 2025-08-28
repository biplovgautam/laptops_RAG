from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
import time
import os
from pinecone import Pinecone
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def scrape_laptops():
    """Scrape laptop data from website"""
    print("Starting web scraping...")
    
    # Chrome setup
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=options)

    scraped_data = []
    
    try:
        for page in range(1, 10):
            url = f"https://webscraper.io/test-sites/e-commerce/static/computers/laptops?page={page}"
            driver.get(url)
            time.sleep(2)

            titles = driver.find_elements(By.CLASS_NAME, "title")
            prices = driver.find_elements(By.CLASS_NAME, "price")
            descriptions = driver.find_elements(By.CLASS_NAME, "description")
            ratings = driver.find_elements(By.CLASS_NAME, "ratings")

            for i in range(len(titles)):
                laptop_text = f"{titles[i].text} costs {prices[i].text}. Features: {descriptions[i].text}. {ratings[i].text}"
                scraped_data.append({
                    "text": laptop_text,
                    "title": titles[i].text,
                    "price": prices[i].text,
                    "category": "laptop"
                })
                
    except Exception as e:
        print(f"Error during scraping: {e}")
    finally:
        driver.quit()
    
    print(f"✓ Scraped {len(scraped_data)} laptops")
    return scraped_data

def store_in_pinecone(scraped_data):
    """Store scraped data in Pinecone vector database"""
    
    if not os.environ.get("PINECONE_API_KEY"):
        print("❌ PINECONE_API_KEY not found in environment variables")
        return None
    
    try:
        print("Storing in Pinecone...")
        
        # Initialize Pinecone
        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        
        # Create index
        index_name = "laptop-products"
        
        if not pc.has_index(index_name):
            pc.create_index_for_model(
                name=index_name,
                cloud="aws",
                region="us-east-1",
                embed={
                    "model": "llama-text-embed-v2",
                    "field_map": {"text": "chunk_text"}
                }
            )
            print(f"Created index: {index_name}")
            time.sleep(10)  # Wait for index creation
        
        # Get index
        index = pc.Index(index_name)
        
        # Prepare records for upsert
        records = []
        for i, item in enumerate(scraped_data):
            record = {
                "_id": f"laptop_{i+1}",
                "chunk_text": item["text"],
                "category": item["category"],
                "title": item["title"],
                "price": item["price"]
            }
            records.append(record)
        
        # Upsert data
        index.upsert_records("laptops", records)
        print(f"✓ Stored {len(records)} laptops in Pinecone")
        
        # Wait for indexing to complete
        print("Waiting for indexing to complete...")
        time.sleep(5)
        
        # Check index stats
        stats = index.describe_index_stats()
        print(f"Index stats: {stats}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error storing in Pinecone: {e}")
        return None

def main():
    """Main scraping and storing pipeline"""
    print("=== Laptop Scraper + Pinecone Storage ===")
    
    try:
        # Step 1: Scrape data
        scraped_data = scrape_laptops()
        
        if not scraped_data:
            print("❌ No data scraped. Exiting.")
            return
        
        # Print scraped data
        print("Scraped laptop data:")
        for item in scraped_data:
            print(f"- {item['text']}")
        
        # Step 2: Store in Pinecone
        success = store_in_pinecone(scraped_data)
        
        if success:
            print("✅ Data successfully stored in Pinecone!")
            print("You can now use the RAG system in rag_system.py")
        else:
            print("❌ Failed to store data in Pinecone")
            
    except Exception as e:
        print(f"❌ Pipeline error: {e}")

if __name__ == "__main__":
    main()
