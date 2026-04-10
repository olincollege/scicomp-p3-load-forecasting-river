"""
scrape data from the iso-ne site and save it to the data/raw directory.
https://www.iso-ne.com/isoexpress/web/reports/load-and-demand/-/tree/dmnd-rt-hourly-sys
steps to scrape:
1. open site
2. click #trig_2
3. put dates in #from and #to (15 day max at once)
4. check if .captcha-text is filled, if not, ask the user to fill it
5. click #HistSubmitBtn
6. the files will be zipped and downloaded to ~/Downloads/historical.zip
7. it should contain a file of the form rt_hourlysysload_YYYYMMDD_YYYYMMDD.csv, extract it and save it to data/raw
8. repeat with previous 15 day period until we reach 7 years ago
"""

import os

import zipfile
from selenium import webdriver
from selenium.webdriver.common.by import By
import time
import datetime

def main():
    # set up the webdriver
    driver = webdriver.Firefox()
    driver.implicitly_wait(1)

    # open the site
    driver.get("https://www.iso-ne.com/isoexpress/web/reports/load-and-demand/-/tree/dmnd-rt-hourly-sys")


    current_start_date = datetime.datetime(2025, 12, 9)
    while current_start_date > datetime.datetime.now() - datetime.timedelta(days=365*7):
        if os.path.exists(os.path.expanduser("~/Downloads/historical.zip")):
            print("Removing existing historical.zip file...")
            os.remove(os.path.expanduser("~/Downloads/historical.zip"))
        
        current_end_date = current_start_date + datetime.timedelta(days=15)
        if current_end_date > datetime.datetime.now():
            current_end_date = datetime.datetime.now()

        print(f"Requesting data from {current_start_date.strftime('%Y-%m-%d')} to {current_end_date.strftime('%Y-%m-%d')}...")

        if not driver.execute_script("return document.getElementById('historical-form').checkVisibility()"):
            # download dialog is closed
            print("Opening download dialog...")
            # click #trig_2
            driver.find_element(By.ID, "trig_2").click()
            # remove readonly attribute from #from and #to
            driver.execute_script("document.getElementById('from').removeAttribute('readonly')")
            driver.execute_script("document.getElementById('to').removeAttribute('readonly')")

        # put dates in #from and #to, making them not readonly first
        
        driver.find_element(By.ID, "from").clear()
        driver.find_element(By.ID, "from").send_keys(current_start_date.strftime("%m/%d/%Y"))
        driver.find_element(By.ID, "to").clear()
        driver.find_element(By.ID, "to").send_keys(current_end_date.strftime("%m/%d/%Y"))

        # check if .captcha-text is filled, if not, ask the user to fill it
        while True:
            captcha_text = driver.find_element(By.CSS_SELECTOR, "#hist_fm .captcha-text").get_attribute("value")
            if captcha_text:
                break
            print("Please fill the captcha and press Enter to continue. DO NOT SUBMIT THE FORM ON THE WEBSITE...")
            input()
        # click #HistSubmitBtn
        driver.find_element(By.ID, "HistSubmitBtn").click()
        print(f"Downloading data from {current_start_date.strftime('%Y-%m-%d')} to {current_end_date.strftime('%Y-%m-%d')}...")
        # poll for the downloaded file in ~/Downloads
        while not os.path.exists(os.path.expanduser("~/Downloads/historical.zip")):
            time.sleep(1)
        time.sleep(3)
        print("File downloaded, extracting...")
        # extract the file and save it to data/raw
        with zipfile.ZipFile(os.path.expanduser("~/Downloads/historical.zip"), "r") as zip_ref:
            zip_ref.extractall("data/raw")
        print("File extracted and moved to data/raw, moving to next period...")
        current_start_date -= datetime.timedelta(days=16)
    driver.quit()
