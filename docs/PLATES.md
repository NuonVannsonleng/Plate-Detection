# License plates of Japan, South Korea, China and the United States

What the plates look like, what the text means, and what our reader gives back. We used this to draw the training plates in [world/plates.py](../world/plates.py).

![Drawn examples](plate_catalogue.png)

*Every plate in this picture was drawn by our own code with a random number. None of them is a real car, and the slogans on the US plates are picked at random.*

## Japan
**Example:** `品川 330 / さ 12-34`

- **Top line:** the issuing office, then a class number. Class 3 means a larger car, class 5 a smaller one, 1 a large truck and 2 a bus.
- **Bottom line:** one hiragana letter and up to four digits. Empty places are shown as dots.
- **Colours:** green on white for private cars, white on green for commercial vehicles, black on yellow for small "kei" cars, yellow on black for commercial kei cars.
- **What we read:** the class number, the hiragana letter, the digits, and the office (138 offices).

## South Korea
**Example:** `12가 3456` or `123가 4567`

- **Private cars:** two digits, one Hangul letter and four digits. Since September 2019 the first part has three digits.
- **Size:** the long plate is 520 × 110 mm. From July 2020 a blue stripe can be on the left edge.
- **Region:** new private plates do not show a region. Yellow plates for taxis, buses and trucks still do, and so do old green plates.
- **Letters:** 바, 사, 아, 자 are for commercial vehicles and 배 is for delivery. 하, 허, 호 are for rental cars.
- **Other colours:** pale blue for electric cars since 2017. From January 2024, bright green for expensive company cars.

## China (mainland)
**Example:** `京A·12345`

- **First character:** the province, for example 京 Beijing, 沪 Shanghai, 粤 Guangdong. There are 31.
- **Second character:** a letter for the city inside that province.
- **Then:** five letters or digits. Electric and plug-in cars have six, often starting with D or F.
- **Colours:** white on blue for small vehicles, black on yellow for large ones, black on pale green for electric cars, black on white for police.
- **Last character:** some plates end with 警 police, 学 learner, 挂 trailer, 港 Hong Kong or 澳 Macau.

## United States
**Example:** `ABC-1234` with the state name above

- **No single design:** every state makes its own, and most states offer many special designs.
- **Number:** usually six or seven letters and digits. `ABC-1234` is the most common pattern, used for example in New York and Texas. California uses `1ABC234`, now also `123ABC4`.
- **Colours:** very different by state. We drew one simplified look for each of the 50 states and Washington, D.C.
- **What we read:** the number, and the state if its name is large enough.

## What we leave out
Diplomatic and military plates, motorcycle plates, Chinese army plates, Hong Kong and Macau local plates, and most special US designs. The reader can give wrong answers on these.

## Sources
All read on 25 December 2026:

- [Vehicle registration plates of Japan](https://en.wikipedia.org/wiki/Vehicle_registration_plates_of_Japan), Wikipedia
- [Vehicle registration plates of South Korea](https://en.wikipedia.org/wiki/Vehicle_registration_plates_of_South_Korea), Wikipedia
- [Vehicle registration plates of China](https://en.wikipedia.org/wiki/Vehicle_registration_plates_of_China), Wikipedia
- [United States license plate designs and serial formats](https://en.wikipedia.org/wiki/United_States_license_plate_designs_and_serial_formats), Wikipedia

- [Electric cars in Korea](https://kojects.com/2019/07/03/electric-cars-in-korea/), Kojects, for the pale blue plates

Wikipedia is a good start but not an official source. For a formal report, check the important facts with each country's transport ministry.
