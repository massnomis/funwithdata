import 'package:material_ui/material_ui.dart';

import '../app.dart';
import '../format.dart';
import '../models.dart';

class OverviewScreen extends StatefulWidget {
  const OverviewScreen({super.key, required this.shop});
  final Shop shop;
  @override
  State<OverviewScreen> createState() => _OverviewScreenState();
}

class _OverviewScreenState extends State<OverviewScreen> {
  late Future<(Overview, Deals)> _future = _load();
  Future<(Overview, Deals)> _load() async {
    final o = await widget.shop.api.overview();
    Deals d;
    try {
      d = await widget.shop.api.deals(minOff: 35, limit: 4);
    } catch (_) {
      d = const Deals(count: 0, deals: []);
    }
    return (o, d);
  }

  @override
  Widget build(BuildContext context) {
    final shop = widget.shop;
    return RefreshIndicator(
      onRefresh: () async => setState(() {
        _future = _load();
      }),
      child: FutureBuilder<(Overview, Deals)>(
        future: _future,
        builder: (context, snap) => AsyncBody(
          shop: shop,
          snapshot: snap,
          onRetry: () => setState(() {
            _future = _load();
          }),
          builder: (data) {
            final (o, deals) = data;
            return ListView(
              padding: const EdgeInsets.all(16),
              children: [
                Text(
                  shop.tr(
                    '${o.stores} stores · ${o.towns} towns · ${o.liveChains} chains live',
                    '${o.stores} חנויות · ${o.towns} יישובים · ${o.liveChains} רשתות פעילות',
                  ),
                  style: Theme.of(context).textTheme.titleMedium,
                ),
                if (o.staleFeeds > 0)
                  Padding(
                    padding: const EdgeInsets.only(top: 4),
                    child: Text(
                      shop.tr(
                        '${o.staleFeeds} chain feeds are behind — their prices may be old.',
                        '${o.staleFeeds} קבצי רשתות מפגרים — המחירים שלהם עלולים להיות ישנים.',
                      ),
                      style: TextStyle(color: Colors.amber.shade300),
                    ),
                  ),
                const SizedBox(height: 16),
                Wrap(
                  spacing: 8,
                  children: [
                    for (final term in ['חלב', 'לחם', 'במבה', 'milk', 'eggs'])
                      ActionChip(
                        label: Text(term),
                        onPressed: () => shop.searchFor(term),
                      ),
                  ],
                ),
                const SizedBox(height: 24),
                Text(
                  shop.tr('Biggest deals now', 'המבצעים הגדולים עכשיו'),
                  style: Theme.of(context).textTheme.titleMedium,
                ),
                for (final (deal, _) in deals.grouped)
                  ListTile(
                    title: Text(deal.name),
                    subtitle: Text(
                      '${deal.banner}${deal.cityEn != null ? ' · ${deal.cityEn}' : ''}',
                    ),
                    trailing: Text(
                      '${shekel(deal.price)}  −${deal.off.round()}%',
                    ),
                    onTap: deal.barcode == null
                        ? null
                        : () => _openProduct(context, shop, deal.barcode!),
                  ),
                const SizedBox(height: 16),
                OutlinedButton.icon(
                  icon: const Icon(Icons.map),
                  label: Text(
                    shop.tr(
                      'Stores map — towns shaded by store count',
                      'מפת חנויות — יישובים מוצללים לפי מספר חנויות',
                    ),
                  ),
                  onPressed: () => shop.goTab(4),
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}

void _openProduct(BuildContext context, Shop shop, String barcode) {
  Navigator.of(context).push(
    MaterialPageRoute(
      builder: (_) => ProductScreen(shop: shop, barcode: barcode),
    ),
  );
}

class SearchScreen extends StatefulWidget {
  const SearchScreen({super.key, required this.shop});
  final Shop shop;
  @override
  State<SearchScreen> createState() => _SearchScreenState();
}

class _SearchScreenState extends State<SearchScreen> {
  final _controller = TextEditingController();
  Future<SearchResult>? _future;
  String _term = '';

  @override
  void initState() {
    super.initState();
    widget.shop.addListener(_pending);
  }

  @override
  void dispose() {
    widget.shop.removeListener(_pending);
    _controller.dispose();
    super.dispose();
  }

  void _pending() {
    final term = widget.shop.pendingSearch;
    if (term != null && term != _term) {
      widget.shop.pendingSearch = null;
      _controller.text = term;
      _run(term);
    }
  }

  void _run(String term) {
    final t = term.trim();
    if (t.isEmpty) return;
    setState(() {
      _term = t;
      _future = widget.shop.api.search(t);
    });
  }

  @override
  Widget build(BuildContext context) {
    final shop = widget.shop;
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.all(16),
          child: TextField(
            key: const Key('search-field'),
            controller: _controller,
            textInputAction: TextInputAction.search,
            onSubmitted: _run,
            decoration: InputDecoration(
              hintText: shop.tr(
                'Search a product — milk, חלב, במבה…',
                'חפשו מוצר — חלב, לחם, במבה…',
              ),
              prefixIcon: const Icon(Icons.search),
              border: const OutlineInputBorder(),
            ),
          ),
        ),
        Expanded(
          child: _future == null
              ? Center(
                  child: Text(
                    shop.tr(
                      'Type a product to see prices everywhere.',
                      'הקלידו מוצר כדי לראות מחירים בכל מקום.',
                    ),
                  ),
                )
              : FutureBuilder<SearchResult>(
                  future: _future,
                  builder: (context, snap) => AsyncBody(
                    shop: shop,
                    snapshot: snap,
                    onRetry: () => _run(_term),
                    builder: (r) {
                      if (r.collecting) {
                        return Center(
                          child: Padding(
                            padding: const EdgeInsets.all(24),
                            child: Column(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                const CircularProgressIndicator(),
                                const SizedBox(height: 12),
                                Text(
                                  shop.tr(
                                    'Collecting prices for "$_term" — first search of a new word takes a moment.',
                                    'אוספים מחירים עבור "$_term" — חיפוש ראשון של מילה חדשה לוקח רגע.',
                                  ),
                                ),
                                TextButton(
                                  onPressed: () => _run(_term),
                                  child: Text(
                                    shop.tr('Check again', 'בדקו שוב'),
                                  ),
                                ),
                              ],
                            ),
                          ),
                        );
                      }
                      if (r.results.isEmpty) {
                        return Center(
                          child: Padding(
                            padding: const EdgeInsets.all(24),
                            child: Text(
                              shop.tr(
                                'No products found for "$_term". Try a shorter word.',
                                'לא נמצאו מוצרים עבור "$_term". נסו מילה קצרה יותר.',
                              ),
                              textAlign: TextAlign.center,
                            ),
                          ),
                        );
                      }
                      final dated = collectedLabel(
                        r.pricesAsOf,
                        hebrew: shop.hebrew,
                      );
                      return ListView.builder(
                        itemCount: r.results.length + 1,
                        itemBuilder: (context, i) {
                          if (i == 0) {
                            return Padding(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 16,
                                vertical: 4,
                              ),
                              child: Text(
                                [
                                  shop.tr(
                                    '${r.count} products',
                                    '${r.count} מוצרים',
                                  ),
                                  if (r.source == 'catalogue')
                                    shop.tr(
                                      'most-sold subset until the full search is collected',
                                      'מבחר הנמכרים ביותר עד שהחיפוש המלא ייאסף',
                                    ),
                                  ?dated,
                                ].join(' · '),
                              ),
                            );
                          }
                          final item = r.results[i - 1];
                          return ListTile(
                            title: Text(item.name),
                            subtitle: Text(
                              [
                                ?item.manufacturer,
                                if (item.stores != null)
                                  shop.tr(
                                    '${item.stores} stores',
                                    '${item.stores} חנויות',
                                  ),
                              ].join(' · '),
                            ),
                            trailing: item.typical == null
                                ? null
                                : Text(shekel(item.typical)),
                            onTap: () =>
                                _openProduct(context, shop, item.barcode),
                          );
                        },
                      );
                    },
                  ),
                ),
        ),
      ],
    );
  }
}

class ProductScreen extends StatefulWidget {
  const ProductScreen({super.key, required this.shop, required this.barcode});
  final Shop shop;
  final String barcode;
  @override
  State<ProductScreen> createState() => _ProductScreenState();
}

class _ProductScreenState extends State<ProductScreen> {
  late Future<Product> _future = widget.shop.api.product(widget.barcode);

  @override
  Widget build(BuildContext context) {
    final shop = widget.shop;
    return Scaffold(
      appBar: AppBar(title: Text(shop.tr('Product', 'מוצר'))),
      body: FutureBuilder<Product>(
        future: _future,
        builder: (context, snap) => AsyncBody(
          shop: shop,
          snapshot: snap,
          onRetry: () => setState(() {
            _future = shop.api.product(widget.barcode);
          }),
          builder: (p) {
            if (p.collecting) {
              return Center(
                child: Text(shop.tr('Collecting prices…', 'אוספים מחירים…')),
              );
            }
            final dated = collectedLabel(p.pricesAsOf, hebrew: shop.hebrew);
            return ListView(
              padding: const EdgeInsets.all(16),
              children: [
                Text(
                  p.name ?? p.barcode,
                  style: Theme.of(context).textTheme.titleLarge,
                ),
                if (p.manufacturer != null) Text(p.manufacturer!),
                const SizedBox(height: 8),
                Text(
                  dated ??
                      shop.tr(
                        'Price date unknown — treat as possibly old.',
                        'תאריך המחירים לא ידוע — ייתכן שהם ישנים.',
                      ),
                ),
                const SizedBox(height: 16),
                Wrap(
                  spacing: 24,
                  runSpacing: 8,
                  children: [
                    _stat(
                      context,
                      shop.tr('Typical', 'טיפוסי'),
                      shekel(p.typical),
                    ),
                    _stat(
                      context,
                      shop.tr('Cheapest', 'הכי זול'),
                      shekel(p.min),
                    ),
                    _stat(
                      context,
                      shop.tr('Dearest', 'הכי יקר'),
                      shekel(p.max),
                    ),
                    _stat(
                      context,
                      shop.tr('Stores', 'חנויות'),
                      p.stores?.toString() ?? '—',
                    ),
                  ],
                ),
                if (p.cheapestPrice != null) ...[
                  const SizedBox(height: 16),
                  Text(
                    shop.tr(
                      'Cheapest: ${p.cheapestBanner ?? ''} ${p.cheapestStore ?? ''}, ${p.cheapestCity ?? ''} — ${shekel(p.cheapestPrice)}',
                      'הכי זול: ${p.cheapestBanner ?? ''} ${p.cheapestStore ?? ''}, ${p.cheapestCity ?? ''} — ${shekel(p.cheapestPrice)}',
                    ),
                  ),
                ],
                const SizedBox(height: 16),
                FilledButton.icon(
                  key: const Key('add-to-basket'),
                  icon: const Icon(Icons.add_shopping_cart),
                  label: Text(shop.tr('Add to basket', 'הוסיפו לסל')),
                  onPressed: () {
                    shop.addToBasket(p.barcode, p.name ?? p.barcode);
                    ScaffoldMessenger.of(context).showSnackBar(
                      SnackBar(
                        content: Text(shop.tr('Added to basket', 'נוסף לסל')),
                      ),
                    );
                  },
                ),
                const SizedBox(height: 24),
                Text(
                  shop.tr('By chain', 'לפי רשת'),
                  style: Theme.of(context).textTheme.titleMedium,
                ),
                for (final b in p.banners)
                  ListTile(
                    dense: true,
                    title: Text(b.banner),
                    subtitle: Text(
                      shop.tr(
                        '${b.stores ?? 0} stores',
                        '${b.stores ?? 0} חנויות',
                      ),
                    ),
                    trailing: SizedBox(
                      width: 150,
                      child: Text(
                        '${shekel(b.min)} – ${shekel(b.max)} · ${shop.tr('median', 'חציון')} ${shekel(b.median)}',
                        textAlign: TextAlign.end,
                      ),
                    ),
                  ),
              ],
            );
          },
        ),
      ),
    );
  }

  Widget _stat(BuildContext context, String label, String value) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Text(label, style: Theme.of(context).textTheme.labelMedium),
      Text(value, style: Theme.of(context).textTheme.titleLarge),
    ],
  );
}
