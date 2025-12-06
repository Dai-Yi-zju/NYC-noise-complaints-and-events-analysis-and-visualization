import pandas as pd
import requests
import re
import time

API_KEY = "00f0ca533a304f74af49d9118a14f4ee"
GEO_URL = "https://api.nyc.gov/geoclient/v2/blockface"

headers = {"Ocp-Apim-Subscription-Key": API_KEY}

# 1. 读取数据
df_event = pd.read_parquet("data/event.parquet").copy()

# ------------------------------------------------------
# 2. 解析 Event Location → onStreet / crossStreetOne / crossStreetTwo
# ------------------------------------------------------
def parse_location(loc):
    """
    把 'BROADWAY between WEST 114 STREET and WEST 116 STREET'
    拆成 3 部分:
    - onStreet
    - crossStreetOne
    - crossStreetTwo
    """
    try:
        loc = loc.strip().upper()

        # 正则匹配三部分
        pattern = r"^(.*?)\s+BETWEEN\s+(.*?)\s+AND\s+(.*)$"
        m = re.match(pattern, loc)

        if not m:
            return None, None, None

        on_street  = m.group(1).strip()
        cross1     = m.group(2).strip()
        cross2     = m.group(3).strip()

        return on_street.title(), cross1.title(), cross2.title()

    except:
        return None, None, None


# ------------------------------------------------------
# 3. 调用 blockface API 获取经纬度
# ------------------------------------------------------
def geocode_blockface(onStreet, cross1, cross2, borough):
    """调用 NYC Geoclient blockface API 并返回 midpoint(lat, lon)."""

    if not onStreet or not cross1 or not cross2:
        return None, None

    params = {
        "onStreet": onStreet,
        "crossStreetOne": cross1,
        "crossStreetTwo": cross2,
        "borough": borough
    }

    try:
        resp = requests.get(GEO_URL, params=params, headers=headers)
        data = resp.json()

        bf = data.get("blockface", {})

        lat_from = bf.get("latitudeOfFromIntersection")
        lon_from = bf.get("longitudeOfFromIntersection")
        lat_to   = bf.get("latitudeOfToIntersection")
        lon_to   = bf.get("longitudeOfToIntersection")

        if None in (lat_from, lon_from, lat_to, lon_to):
            return None, None

        # 转为 float 计算中点
        lat_from = float(lat_from)
        lon_from = float(lon_from)
        lat_to   = float(lat_to)
        lon_to   = float(lon_to)

        lat_mid = (lat_from + lat_to) / 2
        lon_mid = (lon_from + lon_to) / 2

        return lat_mid, lon_mid

    except Exception as e:
        return None, None


# ------------------------------------------------------
# 4. 为整个 DataFrame 添加经纬度列
# ------------------------------------------------------
mid_lats = []
mid_lons = []

for idx, row in df_event.iterrows():
    borough = row["Event Borough"].title()
    loc     = row["Event Location"]

    onStreet, cross1, cross2 = parse_location(loc)

    lat, lon = geocode_blockface(onStreet, cross1, cross2, borough)

    mid_lats.append(lat)
    mid_lons.append(lon)
    print(f"[{idx}] {borough} | {loc} → lat={lat}, lon={lon}")
    # 防止超过 API 限制，每次 sleep 0.1s
    time.sleep(0.1)

df_event["mid_lat"] = mid_lats
df_event["mid_lon"] = mid_lons


# ------------------------------------------------------
# 5. 保存新 parquet 或者直接打印
# ------------------------------------------------------
df_event.to_parquet("data/event_with_location.parquet", index=False)

print(df_event.head())
print("Done! 经纬度已生成 → mid_lat, mid_lon")
