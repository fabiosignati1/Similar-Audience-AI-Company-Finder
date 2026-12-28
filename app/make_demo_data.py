"""Build a demo dataset of 600 FICTIONAL companies, so the app can be opened without the
licensed Orbis data and without any API key.

    python make_demo_data.py

50 business profiles x 4 specialisations x 3 countries. Names, sizes and technologies are generated
with a fixed seed, so everyone gets the same companies. It writes demo_data/ (config.json,
payload.parquet, embeddings.npz, embeddings.sig). The vectors come from
intfloat/multilingual-e5-base, which runs locally: the first run downloads about 1 GB.
"""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "demo_data"
MODEL_ID, DIM = "intfloat/multilingual-e5-base", 768
FIELDS = ["activity", "industries", "target", "business_model", "stack"]
SECTIONS = {
    "A": "Agriculture, forestry and fishing", "C": "Manufacturing",
    "D": "Electricity, gas, steam and air conditioning supply",
    "E": "Water supply, sewerage, waste management", "F": "Construction",
    "G": "Wholesale and retail trade", "H": "Transportation and storage",
    "I": "Accommodation and food service activities",
    "J": "Publishing, broadcasting and content production",
    "K": "Telecommunication, computer programming and consulting", "L": "Financial and insurance activities",
    "M": "Real estate activities", "N": "Professional, scientific and technical activities",
    "O": "Administrative and support service activities", "Q": "Education",
    "R": "Human health and social work activities",
}
PRODUCER, RETAILER = "Producer / Manufacturer - Product sales", "Reseller / Distributor - Product sales"
SERVICES, SAAS = "Professional services - Project / time-based", "Subscription / SaaS - Recurring fees"
BROKER, OPERATOR = "Broker / Agency - Commissions", "Asset operator / Network - Usage fees"

# section, NACE code, activity ({} = specialisation), specialisations, industries, target, model
PROFILES = [
    ("A", "01.13", "Growing and packing of {}", ["fresh vegetables and salads", "citrus fruit", "apples and pears", "tomatoes in greenhouses"], "Food; Retail", "B2B", PRODUCER),
    ("C", "10.51", "Dairy production of {}", ["milk and yoghurt", "aged cheese", "butter and cream", "plant-based drinks"], "Retail; Hospitality", "B2B2C", PRODUCER),
    ("C", "10.71", "Industrial bakery producing {}", ["bread and rolls", "biscuits and snacks", "frozen pastries", "gluten-free products"], "Retail; Hospitality", "B2B2C", PRODUCER),
    ("C", "11.07", "Bottling and production of {}", ["mineral water", "soft drinks", "fruit juices", "energy drinks"], "Retail; Hospitality", "B2B2C", PRODUCER),
    ("C", "13.20", "Weaving and finishing of {}", ["technical fabrics", "silk and wool fabrics", "home textiles", "sportswear fabrics"], "Fashion; Furniture", "B2B", PRODUCER),
    ("C", "14.10", "Design and manufacture of {}", ["workwear and uniforms", "luxury clothing", "knitwear", "outdoor clothing"], "Fashion; Retail", "B2B2C", PRODUCER),
    ("C", "17.21", "Manufacture of cardboard and paper packaging for {}", ["food products", "e-commerce shipping", "pharmaceuticals", "luxury goods"], "Food; E-commerce; Pharmaceuticals", "B2B", PRODUCER),
    ("C", "20.42", "Manufacture of cosmetics: {}", ["skincare products", "make-up", "perfumes", "hair care products"], "Retail; Pharmacies", "B2B2C", PRODUCER),
    ("C", "20.30", "Production of paints and coatings for {}", ["buildings", "cars and commercial vehicles", "ships", "wood and furniture"], "Construction; Automotive", "B2B", PRODUCER),
    ("C", "21.20", "Manufacture of pharmaceutical preparations: {}", ["generic medicines", "vaccines", "cancer treatments", "over-the-counter medicines"], "Healthcare; Pharmacies", "B2B; B2G", PRODUCER),
    ("C", "22.22", "Manufacture of plastic packaging: {}", ["bottles and caps", "food trays and films", "containers for cosmetics", "recycled plastic crates"], "Food; Cosmetics; Beverages", "B2B", PRODUCER),
    ("C", "23.13", "Manufacture of glass packaging: {}", ["bottles for wine and spirits", "jars for food", "bottles for perfumes and cosmetics", "vials for medicines"], "Beverages; Food; Cosmetics", "B2B", PRODUCER),
    ("C", "24.10", "Production of steel: {}", ["flat steel for cars", "steel for construction", "stainless steel", "special steel for tools"], "Automotive; Construction", "B2B", PRODUCER),
    ("C", "26.51", "Manufacture of electronic instruments: {}", ["industrial sensors", "laboratory instruments", "smart energy meters", "navigation systems"], "Manufacturing; Energy; Research", "B2B", PRODUCER),
    ("C", "27.12", "Manufacture of electrical equipment: {}", ["charging stations for electric vehicles", "power transformers", "low-voltage switchgear", "industrial batteries"], "Energy; Automotive; Construction", "B2B", PRODUCER),
    ("C", "28.99", "Manufacture of machines and automation for {}", ["food packaging lines", "car assembly plants", "warehouses and logistics", "pharmaceutical production"], "Food; Automotive; Logistics", "B2B", PRODUCER),
    ("C", "29.32", "Manufacture of car components: {}", ["brakes and suspensions", "seats and interiors", "battery packs for electric cars", "lighting systems"], "Automotive", "B2B", PRODUCER),
    ("C", "31.00", "Manufacture of furniture: {}", ["office furniture", "fitted kitchens", "hotel furniture", "sofas and armchairs"], "Retail; Hospitality; Offices", "B2B; B2C", PRODUCER),
    ("C", "32.50", "Manufacture of medical devices: {}", ["orthopaedic implants", "surgical instruments", "dental equipment", "patient monitoring devices"], "Healthcare", "B2B; B2G", PRODUCER),
    ("D", "35.12", "Production and sale of electricity from {}", ["wind farms", "solar power plants", "hydroelectric plants", "biomass plants"], "Cross-industry; Households", "B2B; B2C", OPERATOR),
    ("E", "36.00", "Integrated water services: {}", ["drinking water supply", "wastewater treatment", "sewer network maintenance", "industrial water treatment"], "Public Sector; Households", "B2G; B2C", OPERATOR),
    ("E", "38.21", "Collection and recycling of {}", ["municipal waste", "paper and cardboard", "electronic waste", "industrial and hazardous waste"], "Public Sector; Manufacturing", "B2G; B2B", SERVICES),
    ("F", "41.00", "Construction of {}", ["residential buildings", "hospitals and schools", "offices and shopping centres", "industrial plants and warehouses"], "Real Estate; Public Sector", "B2B; B2G", SERVICES),
    ("F", "42.11", "Civil engineering works: {}", ["roads and motorways", "railways and metro lines", "bridges and tunnels", "ports and airports"], "Public Sector; Transport", "B2G", SERVICES),
    ("G", "46.46", "Wholesale distribution of {}", ["medicines to pharmacies", "hospital supplies", "veterinary products", "cosmetics and personal care"], "Pharmacies; Healthcare", "B2B", RETAILER),
    ("G", "46.31", "Wholesale distribution of {}", ["fresh food to restaurants", "wine and beverages to hotels", "frozen food to supermarkets", "organic food to shops"], "Hospitality; Retail", "B2B", RETAILER),
    ("G", "47.11", "Food retail: {}", ["supermarket chain", "discount supermarket chain", "convenience stores in city centres", "hypermarkets"], "Consumer Goods", "B2C", RETAILER),
    ("G", "47.71", "Retail sale of {}", ["fast-fashion clothing", "shoes and leather goods", "children's clothing", "sportswear"], "Consumer Goods", "B2C", RETAILER),
    ("G", "47.52", "Retail sale of {}", ["DIY and garden products", "consumer electronics and appliances", "furniture and home decor", "books and stationery"], "Consumer Goods", "B2C", RETAILER),
    ("H", "49.41", "Road freight transport and logistics: {}", ["refrigerated transport for food", "parcel delivery for e-commerce", "transport of chemicals", "car transport for manufacturers"], "Food; E-commerce; Automotive", "B2B", SERVICES),
    ("H", "49.31", "Passenger transport services: {}", ["city buses and trams", "regional trains", "long-distance coaches", "airport shuttles"], "Public Sector; Travel", "B2C; B2G", OPERATOR),
    ("H", "52.10", "Warehousing and logistics services for {}", ["food and beverages", "fashion and e-commerce", "pharmaceuticals at controlled temperature", "industrial spare parts"], "Food; Fashion; Pharmaceuticals", "B2B", SERVICES),
    ("H", "52.31", "Freight forwarding: {}", ["sea freight", "air freight", "customs clearance", "rail freight across Europe"], "Manufacturing; Retail", "B2B", BROKER),
    ("I", "55.10", "Operation of {}", ["business hotels", "seaside resorts", "luxury hotels", "budget hotels"], "Travel; Events", "B2C; B2B", OPERATOR),
    ("I", "56.22", "Contract catering for {}", ["schools", "hospitals", "company canteens", "airlines and trains"], "Education; Healthcare; Transport", "B2B; B2G", SERVICES),
    ("J", "58.12", "Publishing of {}", ["daily newspapers", "school textbooks", "scientific journals", "lifestyle magazines"], "Education; Consumer Goods", "B2C; B2B", SAAS),
    ("K", "61.10", "Telecommunications: {}", ["fibre broadband for homes", "mobile networks", "business connectivity and data centres", "satellite connections"], "Cross-industry; Households", "B2C; B2B", SAAS),
    ("K", "62.10", "Development of software for {}", ["hospitals and clinics", "supply chain and logistics", "banks and insurers", "retail and e-commerce"], "Healthcare; Logistics; Banking; Retail", "B2B", SAAS),
    ("K", "62.20", "IT consulting: {}", ["cloud migration", "cybersecurity services", "data analytics and artificial intelligence", "ERP system integration"], "Banking; Manufacturing; Public Sector", "B2B", SERVICES),
    ("L", "64.19", "Banking services: {}", ["loans to small businesses", "retail banking for families", "private banking", "online current accounts"], "Cross-industry; Households", "B2C; B2B", "Bank - Interest and fees"),
    ("L", "65.12", "Insurance: {}", ["car and home insurance", "health insurance", "business liability insurance", "transport and cargo insurance"], "Cross-industry; Households", "B2C; B2B", "Insurer - Premiums"),
    ("M", "68.20", "Rental and management of {}", ["office buildings", "logistics warehouses", "social housing", "shopping centres"], "Real Estate; Retail", "B2B; B2C", "Rental / Leasing - Rents"),
    ("N", "69.20", "Accounting services: {}", ["statutory audit of financial statements", "tax advice", "payroll processing", "due diligence for acquisitions"], "Cross-industry; Banking", "B2B", SERVICES),
    ("N", "70.20", "Management consulting: {}", ["corporate strategy", "supply chain improvement", "sustainability and ESG reporting", "human resources and organisation"], "Manufacturing; Banking; Energy", "B2B", SERVICES),
    ("N", "71.12", "Engineering and design of {}", ["energy plants", "transport infrastructure", "industrial buildings", "water networks"], "Energy; Public Sector; Construction", "B2B; B2G", SERVICES),
    ("N", "73.11", "Advertising and marketing: {}", ["creative campaigns for product launches", "digital and social media marketing", "media planning and buying", "branding and packaging design"], "Consumer Goods; Cosmetics; Automotive", "B2B", BROKER),
    ("O", "78.20", "Staffing services: {}", ["temporary workers for factories", "nurses and care workers", "IT specialists", "seasonal staff for hotels"], "Manufacturing; Healthcare; Hospitality", "B2B", SERVICES),
    ("O", "80.01", "Security services: {}", ["guards for shops and offices", "alarm monitoring", "airport security checks", "cash transport"], "Retail; Banking; Transport", "B2B; B2G", SERVICES),
    ("Q", "85.40", "Education and training: {}", ["private university", "professional training for companies", "online language courses", "technical institutes"], "Education; Cross-industry", "B2C; B2B", SAAS),
    ("R", "86.10", "Healthcare services: {}", ["private hospitals", "diagnostic laboratories", "residential care for the elderly", "rehabilitation clinics"], "Healthcare; Households", "B2C; B2G", SERVICES),
]
COUNTRIES = ["IT", "DE", "FR", "GB", "ES", "NL", "PL", "SE", "BE", "AT"]
PREFIX = ["Al", "Bel", "Cor", "Dal", "Er", "Fen", "Gal", "Hal", "Is", "Jor", "Kel", "Lum", "Mar", "Nor",
          "Or", "Pel", "Quin", "Ros", "Sil", "Tor", "Ul", "Val", "Wen", "Zan"]
MIDDLE = ["a", "e", "i", "o", "an", "en", "ir", "or", "ul", "av"]
SUFFIX = ["berg", "dale", "dor", "feld", "gard", "lin", "mont", "nova", "ria", "stad", "tis", "vik"]
TECH = ["SAP", "Oracle", "Salesforce", "HubSpot", "Azure", "AWS", "Excel", "Power BI", "Tableau",
        "ServiceNow", "Workday", "SharePoint"]
TECH_IT = ["Python", "Java", "AWS", "Azure", "Kubernetes", "Docker", "Databricks", "Snowflake", "React", "SQL"]


def build_companies():
    """600 invented companies. About 45% have no technologies, as in the original dataset."""
    rng = random.Random(42)
    names = [p + m + s for p in PREFIX for m in MIDDLE for s in SUFFIX]
    rng.shuffle(names)
    rows = []
    for n, (section, nace, activity, specialisations, industries, target, model) in enumerate(PROFILES):
        for j, spec in enumerate(specialisations):
            for c in range(3):
                name = names[len(rows)]
                pool = TECH_IT if section == "K" else TECH
                stack = ", ".join(rng.sample(pool, rng.randint(2, 4))) if rng.random() < 0.55 else ""
                rows.append({
                    "company_name": f"{name} (demo)", "domain": f"{name.lower()}.example",
                    "country": COUNTRIES[(n + j + c * 3) % len(COUNTRIES)], "city": "",
                    "employees": int(1000 * 10 ** rng.uniform(0, 1.4)),
                    "nace_code": nace, "nace_division": nace[:2],
                    "nace_section": section, "nace_section_label": SECTIONS[section],
                    "f_activity": activity.format(spec), "f_industries": industries,
                    "f_target": target, "f_business_model": model, "f_stack": stack,
                })
    return pd.DataFrame(rows)


def main():
    from sentence_transformers import SentenceTransformer

    OUT.mkdir(exist_ok=True)
    df = build_companies()
    print(f"Embedding {len(df)} fictional companies with {MODEL_ID} (first run: ~1 GB download)...")
    model = SentenceTransformer(MODEL_ID)
    emb = {}
    for c in FIELDS:
        texts = df["f_" + c].tolist()
        unique = sorted(set(texts))          # many texts repeat: encode each one once
        vecs = model.encode(["passage: " + t for t in unique], normalize_embeddings=True)
        lookup = {t: i for i, t in enumerate(unique)}
        emb[c] = np.asarray(vecs, dtype="float32")[[lookup[t] for t in texts]]

    df.to_parquet(OUT / "payload.parquet", index=False)
    np.savez_compressed(OUT / "embeddings.npz", **emb)
    (OUT / "embeddings.sig").write_text(hashlib.md5((OUT / "embeddings.npz").read_bytes()).hexdigest())
    (OUT / "config.json").write_text(json.dumps({
        "model_id": MODEL_ID, "backend": "local", "dim": DIM, "fields": FIELDS,
        "query_prefix": "query: ", "passage_prefix": "passage: ", "demo": True,
    }, indent=2), encoding="utf-8")
    print("Demo data ready in", OUT)


if __name__ == "__main__":
    main()
