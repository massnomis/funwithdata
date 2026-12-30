import 'package:material_ui/material_ui.dart';

import 'api.dart';
import 'models.dart';
import 'screens/basket_deals.dart';
import 'screens/home_search.dart';
import 'screens/stores_map.dart';

/// App-wide state: API client, language, basket lines. Plain
/// ChangeNotifier — the pilot judges Flutter itself, not a state library.
class Shop extends ChangeNotifier {
  Shop({BasketApi? api}) : api = api ?? BasketApi();
  final BasketApi api;

  bool hebrew = true;
  String tr(String en, String he) => hebrew ? he : en;

  final List<BasketLine> basket = [];
  int tab = 0;
  String? pendingSearch;

  void toggleLanguage() {
    hebrew = !hebrew;
    notifyListeners();
  }

  void goTab(int i) {
    tab = i;
    notifyListeners();
  }

  void searchFor(String term) {
    pendingSearch = term;
    tab = 2;
    notifyListeners();
  }

  void addToBasket(String barcode, String label) {
    final bc = int.tryParse(barcode);
    if (bc == null) return;
    for (final line in basket) {
      if (line.barcodes.length == 1 && line.barcodes.first == bc) {
        line.qty = (line.qty + 1).clamp(0, 50);
        notifyListeners();
        return;
      }
    }
    basket.add(
      BasketLine(
        label: label.length > 120 ? label.substring(0, 120) : label,
        qty: 1,
        barcodes: [bc],
      ),
    );
    notifyListeners();
  }

  void setQty(BasketLine line, double qty) {
    if (qty <= 0) {
      basket.remove(line);
    } else {
      line.qty = qty.clamp(0.25, 50);
    }
    notifyListeners();
  }
}

class BasketMapApp extends StatefulWidget {
  const BasketMapApp({super.key, this.shop});
  final Shop? shop;
  @override
  State<BasketMapApp> createState() => _BasketMapAppState();
}

class _BasketMapAppState extends State<BasketMapApp> {
  late final Shop shop = widget.shop ?? Shop();

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: shop,
      builder: (context, _) => MaterialApp(
        title: 'Basket Map',
        debugShowCheckedModeBanner: false,
        // Hebrew first, RTL automatic from locale.
        locale: shop.hebrew ? const Locale('he') : const Locale('en'),
        supportedLocales: const [Locale('he'), Locale('en')],
        localizationsDelegates: GlobalMaterialLocalizations.delegates,
        theme: ThemeData(
          colorScheme: ColorScheme.fromSeed(
            seedColor: const Color(0xFFF59E0B), // amber, as Swift BasketMap
            brightness: Brightness.dark,
          ),
          useMaterial3: true,
          fontFamily: 'NotoSansHebrew',
        ),
        home: _Shell(shop: shop),
      ),
    );
  }
}

class _Shell extends StatefulWidget {
  const _Shell({required this.shop});
  final Shop shop;
  @override
  State<_Shell> createState() => _ShellState();
}

class _ShellState extends State<_Shell> {
  /// Tabs build on first visit only: the map must not fetch tiles or
  /// polygons before anyone opens it (also keeps widget tests offline).
  final _visited = <int>{0};

  @override
  Widget build(BuildContext context) {
    final shop = widget.shop;
    _visited.add(shop.tab);
    Widget page(int i, Widget child) =>
        _visited.contains(i) ? child : const SizedBox.shrink();
    final pages = [
      page(0, OverviewScreen(shop: shop)),
      page(1, BasketScreen(shop: shop)),
      page(2, SearchScreen(shop: shop)),
      page(3, DealsScreen(shop: shop)),
      page(4, StoresMapScreen(shop: shop)),
    ];
    return Scaffold(
      appBar: AppBar(
        title: Text(shop.tr('Basket Map', 'מפת הסל')),
        actions: [
          TextButton(
            key: const Key('lang-toggle'),
            onPressed: shop.toggleLanguage,
            child: Text(shop.hebrew ? 'EN' : 'עברית'),
          ),
        ],
      ),
      body: IndexedStack(index: shop.tab, children: pages),
      bottomNavigationBar: NavigationBar(
        selectedIndex: shop.tab,
        onDestinationSelected: shop.goTab,
        destinations: [
          NavigationDestination(
            icon: const Icon(Icons.home),
            label: shop.tr('Home', 'בית'),
          ),
          NavigationDestination(
            icon: Badge(
              isLabelVisible: shop.basket.isNotEmpty,
              label: Text('${shop.basket.length}'),
              child: const Icon(Icons.shopping_basket),
            ),
            label: shop.tr('Basket', 'סל'),
          ),
          NavigationDestination(
            icon: const Icon(Icons.search),
            label: shop.tr('Search', 'חיפוש'),
          ),
          NavigationDestination(
            icon: const Icon(Icons.local_offer),
            label: shop.tr('Deals', 'מבצעים'),
          ),
          NavigationDestination(
            icon: const Icon(Icons.map),
            label: shop.tr('Stores', 'חנויות'),
          ),
        ],
      ),
    );
  }
}

/// Shared loading / error / empty states: honest words, a retry that
/// works, never a spinner forever.
class AsyncBody<T> extends StatelessWidget {
  const AsyncBody({
    super.key,
    required this.shop,
    required this.snapshot,
    required this.onRetry,
    required this.builder,
    this.emptyText,
  });
  final Shop shop;
  final AsyncSnapshot<T> snapshot;
  final VoidCallback onRetry;
  final Widget Function(T data) builder;
  final String? emptyText;

  @override
  Widget build(BuildContext context) {
    if (snapshot.connectionState == ConnectionState.waiting &&
        !snapshot.hasData) {
      return const Center(child: CircularProgressIndicator());
    }
    if (snapshot.hasError) {
      final e = snapshot.error;
      final offline =
          e is ApiException &&
          (e.kind == ApiErrorKind.offline || e.kind == ApiErrorKind.timeout);
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(offline ? Icons.cloud_off : Icons.error_outline, size: 40),
              const SizedBox(height: 12),
              Text(
                offline
                    ? shop.tr(
                        'No connection. Check your internet and retry.',
                        'אין חיבור. בדקו את האינטרנט ונסו שוב.',
                      )
                    : shop.tr(
                        'The server could not answer. Try again.',
                        'השרת לא הצליח לענות. נסו שוב.',
                      ),
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 12),
              FilledButton(
                onPressed: onRetry,
                child: Text(shop.tr('Retry', 'נסו שוב')),
              ),
            ],
          ),
        ),
      );
    }
    if (!snapshot.hasData) {
      return Center(
        child: Text(
          emptyText ?? shop.tr('Nothing here yet.', 'אין כאן כלום עדיין.'),
        ),
      );
    }
    return builder(snapshot.data as T);
  }
}
