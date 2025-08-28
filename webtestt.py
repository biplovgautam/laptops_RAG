# # import webdriver 
# from selenium import webdriver 

# # create webdriver object 
# driver = webdriver.Firefox() 

# # get google.co.in 
# driver.get("https://www.laxmibeekeeping.com.np/")

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
import time

element_list = []

# Chrome options
options = webdriver.ChromeOptions()
options.add_argument("--headless")  # comment this out if you want to see the browser
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")

service = Service(ChromeDriverManager().install())
driver = webdriver.Chrome(service=service, options=options)

try:
    for page in range(1, 10):
        # Correct page parameter (previously URL encoded literal %7Bpage%7D)
        url = f"https://webscraper.io/test-sites/e-commerce/static/computers/laptops?page={page}"
        driver.get(url)
        time.sleep(2)  # simple wait; could be replaced with WebDriverWait for robustness

        titles = driver.find_elements(By.CLASS_NAME, "title")
        prices = driver.find_elements(By.CLASS_NAME, "price")
        descriptions = driver.find_elements(By.CLASS_NAME, "description")
        ratings = driver.find_elements(By.CLASS_NAME, "ratings")

        for i in range(len(titles)):
            element_list.append([
                titles[i].text,
                prices[i].text,
                descriptions[i].text,
                ratings[i].text
            ])
finally:
    driver.quit()

for row in element_list:
    print(row)