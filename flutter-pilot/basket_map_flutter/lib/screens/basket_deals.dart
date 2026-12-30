import 'package:material_ui/material_ui.dart';

import '../app.dart';
import '../format.dart';
import '../models.dart';

class BasketScreen extends StatefulWidget {
  const BasketScreen({super.key, required this.shop});
  final Shop shop;
  @override
  State<BasketScreen> createState() => _BasketScreenState();
}

class _BasketScreenState extends State<BasketScreen> {
  Future<BasketAnswer>? _future;

  void _compare() {
    setState(() {
      _future = widget.shop.api.basket(widget.shop.basket);
    });
  }

  @override
  Widget build(BuildContext context) {
    final shop = widget.shop;
    if (shop.basket.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.shopping_basket_outlined, size: 40),
              const SizedBox(height: 12),
              Text(
                shop.tr(
                  'Your basket is empty. Search a product and add it.',
                  'הסל ריק. חפשו מוצר והוסיפו אותו.',
                ),
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 12),
              FilledButton(
                onPressed: () => shop.searchFor('חלב'),
                child: Text(shop.tr('Search milk', 'חפשו חלב')),
              ),
            ],
          ),
        ),
      );
    }
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        for (final line in shop.basket)
          ListTile(
            title: Text(
              line.label,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
            ),
            trailing: SizedBox(
              width: 132,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  IconButton(
                    icon: const Icon(Icons.remove),
                    onPressed: () => shop.setQty(line, line.qty - 1),
                  ),
                  Text(
                    line.qty % 1 == 0
                        ? '${line.qty.toInt()}'
                        : line.qty.toString(),
                  ),
                  IconButton(
                    icon: const Icon(Icons.add),
                    onPressed: () => shop.setQty(line, line.qty + 1),
                  ),
                ],
              ),
            ),
          ),
        TextButton(
          onPressed: () => setState(() {
            shop.basket.clear();
            _future = null;
          }),
          child: Text(shop.tr('Clear basket', 'ניקוי הסל')),
        ),
        Text(
          shop.tr(
            'Cheapest anywhere — Eilat stores often win because they charge no VAT.',
            'הכי זול בכל הארץ — חנויות אילת מנצחות לעיתים כי אין שם מע״מ.',
          ),
        ),
        const SizedBox(height: 8),
        FilledButton.icon(
          key: const Key('compare-basket'),
          icon: const Icon(Icons.compare),
          label: Text(shop.tr('Compare everywhere', 'השוו בכל מקום')),
          onPressed: _compare,
        ),
        if (_future != null) ...[
          const SizedBox(height: 16),
          FutureBuilder<BasketAnswer>(
            future: _future,
            builder: (context, snap) => AsyncBody(
              shop: shop,
              snapshot: snap,
              onRetry: _compare,
              builder: (a) {
                final dated = collectedLabel(a.pricesAsOf, hebrew: shop.hebrew);
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      shop.tr(
                        'Typical total ${shekel(a.typicalTotal)} · ${a.comparedStores ?? 0} stores compared',
                        'סה״כ טיפוסי ${shekel(a.typicalTotal)} · הושוו ${a.comparedStores ?? 0} חנויות',
                      ),
                      style: Theme.of(context).textTheme.titleMedium,
                    ),
                    Text(
                      dated ??
                          shop.tr(
                            'Price date unknown — treat as possibly old.',
                            'תאריך המחירים לא ידוע — ייתכן שהם ישנים.',
                          ),
                    ),
                    const SizedBox(height: 8),
                    for (final s in a.stores.take(20))
                      ListTile(
                        dense: true,
                        title: Text('${s.banner} · ${s.storeName}'),
                        subtitle: Text(
                          _placeLine(
                            shop,
                            s.address,
                            shop.hebrew ? s.city : s.cityEn,
                          ),
                        ),
                        trailing: Text(shekel(s.estTotal ?? s.total)),
                      ),
                    if (a.areas.isNotEmpty)
                      Padding(
                        padding: const EdgeInsets.only(top: 8),
                        child: Text(
                          shop.tr(
                            'Cheapest store known in ${a.areas.length} towns — see the Stores map shading.',
                            'החנות הזולה ביותר ידועה ב־${a.areas.length} יישובים — ראו את הצללת מפת החנויות.',
                          ),
                        ),
                      ),
                  ],
                );
              },
            ),
          ),
        ],
      ],
    );
  }
}

/// Honest address line: street address only where the feed gives one;
/// a town alone is labelled as such, never guessed into a street.
String _placeLine(Shop shop, String? address, String? town) {
  final parts = <String>[
    if (address != null && address.trim().isNotEmpty) address.trim(),
    if (town != null && town.trim().isNotEmpty) town.trim(),
  ];
  if (parts.isEmpty) {
    return shop.tr('Address unknown', 'כתובת לא ידועה');
  }
  if (address == null || address.trim().isEmpty) {
    return '${parts.join(', ')} · ${shop.tr('street address unknown', 'כתובת רחוב לא ידועה')}';
  }
  return parts.join(', ');
}

class DealsScreen extends StatefulWidget {
  const DealsScreen({super.key, required this.shop});
  final Shop shop;
  @override
  State<DealsScreen> createState() => _DealsScreenState();
}

class _DealsScreenState extends State<DealsScreen> {
  double _minOff = 30;
  late Future<Deals> _future = _load();
  Future<Deals> _load() =>
      widget.shop.api.deals(minOff: _minOff.round(), limit: 200);

  @override
  Widget build(BuildContext context) {
    final shop = widget.shop;
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 16, 16, 0),
          child: Row(
            children: [
              Text(shop.tr('At least', 'לפחות')),
              Expanded(
                child: Slider(
                  value: _minOff,
                  min: 10,
                  max: 60,
                  divisions: 10,
                  label: '${_minOff.round()}%',
                  onChanged: (v) => setState(() => _minOff = v),
                  onChangeEnd: (_) => setState(() {
                    _future = _load();
                  }),
                ),
              ),
              Text('${_minOff.round()}% ${shop.tr('off', 'הנחה')}'),
            ],
          ),
        ),
        Expanded(
          child: FutureBuilder<Deals>(
            future: _future,
            builder: (context, snap) => AsyncBody(
              shop: shop,
              snapshot: snap,
              onRetry: () => setState(() {
                _future = _load();
              }),
              builder: (d) {
                final grouped = d.grouped;
                if (grouped.isEmpty) {
                  return Center(
                    child: Text(
                      shop.tr(
                        'No deals that deep right now. Lower the bar.',
                        'אין מבצעים עמוקים כאלה עכשיו. הורידו את הרף.',
                      ),
                    ),
                  );
                }
                return ListView.builder(
                  itemCount: grouped.length,
                  itemBuilder: (context, i) {
                    final (deal, places) = grouped[i];
                    return ListTile(
                      title: Text(deal.name),
                      subtitle: Text(
                        [
                          deal.banner,
                          ?deal.cityEn,
                          if (places > 1)
                            shop.tr('$places places', '$places מקומות'),
                        ].join(' · '),
                      ),
                      trailing: SizedBox(
                        width: 150,
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          crossAxisAlignment: CrossAxisAlignment.end,
                          children: [
                            Text(
                              shekel(deal.price),
                              style: Theme.of(context).textTheme.titleMedium,
                            ),
                            Text(
                              '−${deal.off.round()}% ${shop.tr('vs typical', 'מול טיפוסי')} ${shekel(deal.typical)}',
                              textAlign: TextAlign.end,
                            ),
                          ],
                        ),
                      ),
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
