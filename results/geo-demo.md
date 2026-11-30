# Geolocation demo: Wikimedia Commons videos with known locations

| video | true location | estimate (lat, lon) | radius km | error km | in radius | VLM country / city | license, author |
|---|---|---|---|---|---|---|---|
| [tokyo-shibuya](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing.ogv) | Shibuya Crossing, Tokyo, Japan | 35.7, 139.7 | 30 | 4 | yes | Japan / Tokyo | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0), Emran Kassim |
| [singapore-robinson-road](https://commons.wikimedia.org/wiki/File:Scramble_Crossing_at_Robinson_Road_in_Singapore_-_September_2022.webm) | Robinson Road at Boon Tat Street, Central Business District, Singapore | 1.0, 104.0 | 360 | 35 | yes | Singapore / Singapore | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0), Jun Jie Yam |
| [stockholm-katarinavagen](https://commons.wikimedia.org/wiki/File:Soundscapes_of_Stockholm_(4)_-_street.webm) | Katarinavägen above Slussen, Stockholm, Sweden | 57.0, 12.0 | 1200 | 440 | yes | Sweden / Stockholm | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0), Erik Pålsson |
| [prague-fugnerovo](https://commons.wikimedia.org/wiki/File:Praha,_Fugnerovo_n%C3%A1m%C4%9Bst%C3%AD,_podchod_pod_Sokolskou.ogv) | Sokolská Street underpass at Fügnerovo náměstí, Prague-Nové Město, Czech Republic | 46.0, 16.0 | 540 | 468 | yes | Croatia / Zagreb | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0), Juan de Vojníkov |

Error: great-circle distance from the returned (rounded) estimate to the coordinates on the Commons file page. Frames dominated by people are skipped by `vidquery locate`.
