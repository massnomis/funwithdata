import SwiftUI
import ZiondataKit

/// BasketMap's More menu, in the family pattern (see
/// ZiondataKit/Menu.swift). It used to be one long "Prices" list of
/// eight screens plus "Shops" and two different sections both called
/// data; now each category answers one kind of question, and every
/// row says what it does before you tap it. Destination ids are the
/// same strings the old menu used, so `-screen season` and friends
/// still open the same pages.
enum BasketMenu {
    static var categories: [MenuCategory] {
        [
            MenuCategory(
                id: "food", title: tr("Food prices", "מחירי מזון"),
                detail: tr("What fresh food costs, by kind.",
                           "כמה עולה מזון טרי, לפי סוג."),
                items: [
                    MenuItem(id: "season", title: tr("In season: fruit and vegetables", "בעונה: פירות וירקות"),
                             detail: tr("Seasonal produce prices, and what is cheap now.",
                                        "מחירי תוצרת עונתית, ומה זול עכשיו."),
                             symbol: "carrot"),
                    MenuItem(id: "exotic", title: tr("Exotic fruit", "פירות אקזוטיים"),
                             detail: tr("Dragon fruit, passion fruit and the like, by store.",
                                        "פיטאיה, פסיפלורה וכדומה, לפי חנות."),
                             symbol: "leaf"),
                    MenuItem(id: "meat", title: tr("Meat & cheese per kilo", "בשר וגבינה לקילו"),
                             detail: tr("Counter prices per kilo, so pack sizes cannot hide the price.",
                                        "מחירי מעדנייה לקילו, כדי שגודל האריזה לא יסתיר את המחיר."),
                             symbol: "scalemass"),
                    MenuItem(id: "wholesale", title: tr("Wholesale: Tzrifin market", "סיטונאי: שוק צריפין"),
                             detail: tr("The wholesale survey behind the shelf prices.",
                                        "הסקר הסיטונאי שמאחורי מחירי המדף."),
                             symbol: "building.2"),
                ]),
            MenuCategory(
                id: "compare", title: tr("Compare chains & history", "השוואת רשתות והיסטוריה"),
                detail: tr("Which chain is cheaper, and how prices moved.",
                           "איזו רשת זולה יותר, ואיך המחירים זזו."),
                items: [
                    MenuItem(id: "popular", title: tr("Popular items", "מוצרים פופולריים"),
                             detail: tr("Stocked by the most stores, with the price spread across everyone.",
                                        "מופיעים בחנויות הרבות ביותר, עם טווח המחירים בין כולם."),
                             symbol: "star"),
                    MenuItem(id: "index", title: tr("Staples index: cheapest chains", "מדד מצרכי יסוד: הרשתות הזולות"),
                             detail: tr("Everyday staples priced chain by chain. 100 is the national typical price.",
                                        "מצרכי יסוד יומיומיים לפי רשת. 100 הוא המחיר הטיפוסי הארצי."),
                             symbol: "chart.bar"),
                    MenuItem(id: "chains", title: tr("Chains", "רשתות"),
                             detail: tr("Each chain and banner, and how fresh its price files are.",
                                        "כל רשת ומותג, ועד כמה קבצי המחירים שלה טריים."),
                             symbol: "storefront"),
                    MenuItem(id: "history", title: tr("Price history", "היסטוריית מחירים"),
                             detail: tr("How a product's or staple's price changed over time.",
                                        "איך מחיר של מוצר או מצרך יסוד השתנה עם הזמן."),
                             symbol: "chart.line.uptrend.xyaxis"),
                    MenuItem(id: "assortment", title: tr("Who sells what", "מי מוכר מה"),
                             detail: tr("Which chains carry which products.",
                                        "אילו רשתות מחזיקות אילו מוצרים."),
                             symbol: "list.bullet.rectangle"),
                ]),
            MenuCategory(
                id: "stores", title: tr("Stores", "חנויות"),
                detail: tr("Where the stores are. Addresses are shown only where they are known; a town is never guessed.",
                           "איפה החנויות. כתובות מוצגות רק כשהן ידועות; יישוב לא מנוחש לעולם."),
                items: [
                    MenuItem(id: "storesmap", title: tr("Stores map", "מפת חנויות"),
                             detail: tr("Towns and neighbourhoods shaded by store count. Tap one to see its stores.",
                                        "יישובים ושכונות צבועים לפי מספר החנויות. הקישו על אחד לראות את חנויותיו."),
                             symbol: "map"),
                    MenuItem(id: "neighbourhoods", title: tr("Neighbourhood costs", "עלויות שכונות"),
                             detail: tr("Where the same popular basket is cheapest and dearest, neighbourhood by neighbourhood.",
                                        "איפה אותו סל פופולרי זול ויקר ביותר, שכונה אחר שכונה."),
                             symbol: "map.fill"),
                    MenuItem(id: "directory", title: tr("Store directory", "רשימת החנויות"),
                             detail: tr("Every store, searchable by chain, street or town.",
                                        "כל החנויות, עם חיפוש לפי רשת, רחוב או יישוב."),
                             symbol: "list.bullet"),
                ]),
            MenuCategory(
                id: "map", title: tr("Map options", "אפשרויות מפה"),
                items: [
                    MenuItem(id: "cool", title: tr("Cool 3D map", "מפה תלת־ממדית"),
                             detail: tr("Pitched 3D at city zoom, flat at country zoom.",
                                        "מפה מוטה בתלת־ממד בזום עירוני, שטוחה בזום ארצי."),
                             symbol: "cube"),
                ]),
            MenuCategory(
                id: "data", title: tr("Data & website", "נתונים ואתר"),
                detail: tr("Shelf prices from the chains' own files, before club and coupon discounts.",
                           "מחירי מדף מקבצי הרשתות עצמן, לפני הנחות מועדון וקופונים."),
                items: [
                    MenuItem(id: "pipeline", title: tr("Pipeline: feed freshness", "צנרת: טריות הקבצים"),
                             detail: tr("Which chains' price files are behind, and since when.",
                                        "קבצי המחירים של אילו רשתות מתעכבים, וממתי."),
                             symbol: "arrow.triangle.2.circlepath"),
                    MenuItem(id: "website", title: tr("Open the website", "פתיחת האתר"),
                             detail: tr("supermarket2.ziondata.link, the full site this app follows.",
                                        "supermarket2.ziondata.link, האתר המלא שהאפליקציה עוקבת אחריו."),
                             symbol: "safari"),
                ]),
        ]
    }
}
