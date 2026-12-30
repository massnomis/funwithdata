import 'dart:io';

import 'package:basket_map_flutter/app.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_api.dart';

Future<Shop> pumpApp(WidgetTester tester, {bool offline = false}) async {
  tester.view.physicalSize = const Size(390, 844);
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);
  final shop = Shop(api: fakeApi(offline: offline));
  await tester.pumpWidget(BasketMapApp(shop: shop));
  await tester.pumpAndSettle();
  return shop;
}

void main() {
  setUpAll(() async {
    // Load the bundled Hebrew font so goldens show real text, not the
    // test font's boxes. Goldens stay pinned to Linux.
    final bytes =
        File('assets/fonts/NotoSansHebrew-Regular.ttf').readAsBytesSync();
    final loader = FontLoader('NotoSansHebrew')
      ..addFont(Future.value(ByteData.view(bytes.buffer)));
    await loader.load();
    final root = Platform.environment['FLUTTER_ROOT'] ?? '../flutter';
    final icons = File(
        '$root/bin/cache/artifacts/material_fonts/MaterialIcons-Regular.otf');
    if (icons.existsSync()) {
      final iconBytes = icons.readAsBytesSync();
      final iconLoader = FontLoader('MaterialIcons')
        ..addFont(Future.value(ByteData.view(iconBytes.buffer)));
      await iconLoader.load();
    }
  });

  testWidgets('home shows real counts and stale-feed honesty, Hebrew RTL', (
    tester,
  ) async {
    await pumpApp(tester);
    expect(find.textContaining('2488'), findsOneWidget);
    expect(find.textContaining('מפגרים'), findsOneWidget);
    final dir = Directionality.of(tester.element(find.textContaining('2488')));
    expect(dir, TextDirection.rtl);
  });

  testWidgets('search חלב finds milk, product adds to basket, compare works', (
    tester,
  ) async {
    final shop = await pumpApp(tester);
    await tester.tap(find.text('חיפוש'));
    await tester.pumpAndSettle();
    await tester.enterText(find.byKey(const Key('search-field')), 'חלב');
    await tester.testTextInput.receiveAction(TextInputAction.search);
    await tester.pumpAndSettle();
    expect(find.textContaining('חלב תנובה 3%'), findsOneWidget);
    expect(find.textContaining('241'), findsOneWidget);

    await tester.tap(find.textContaining('חלב תנובה 3%'));
    await tester.pumpAndSettle();
    expect(find.textContaining('₪12.30'), findsWidgets);
    await tester.tap(find.byKey(const Key('add-to-basket')));
    await tester.pumpAndSettle();
    expect(shop.basket.length, 1);

    await tester.tap(find.byIcon(Icons.arrow_back));
    await tester.pumpAndSettle();
    await tester.tap(find.text('סל'));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('compare-basket')));
    await tester.pumpAndSettle();
    expect(find.textContaining('הזגג 11'), findsOneWidget);
    // Unknown street address is labelled, never guessed.
    expect(find.textContaining('כתובת רחוב לא ידועה'), findsOneWidget);
  });

  testWidgets('language toggle flips to English LTR', (tester) async {
    await pumpApp(tester);
    await tester.tap(find.byKey(const Key('lang-toggle')));
    await tester.pumpAndSettle();
    expect(find.text('Basket Map'), findsOneWidget);
    expect(find.textContaining('stores'), findsOneWidget);
  });

  testWidgets('offline shows honest error with retry, not a spinner', (
    tester,
  ) async {
    await pumpApp(tester, offline: true);
    expect(find.textContaining('אין חיבור'), findsOneWidget);
    expect(find.text('נסו שוב'), findsOneWidget);
  });

  testWidgets('empty basket offers a next step', (tester) async {
    await pumpApp(tester);
    await tester.tap(find.text('סל'));
    await tester.pumpAndSettle();
    expect(find.textContaining('הסל ריק'), findsOneWidget);
    expect(find.text('חפשו חלב'), findsOneWidget);
  });

  // Goldens are pinned to ONE platform (Linux CI/VM): font rendering
  // differs on macOS/Windows, so these only run/compare there.
  testWidgets('golden: home Hebrew phone width', (tester) async {
    await pumpApp(tester);
    await expectLater(
      find.byType(MaterialApp),
      matchesGoldenFile('goldens/home_he.png'),
    );
  }, tags: ['golden']);

  testWidgets('golden: search חלב results', (tester) async {
    await pumpApp(tester);
    await tester.tap(find.text('חיפוש'));
    await tester.pumpAndSettle();
    await tester.enterText(find.byKey(const Key('search-field')), 'חלב');
    await tester.testTextInput.receiveAction(TextInputAction.search);
    await tester.pumpAndSettle();
    await expectLater(
      find.byType(MaterialApp),
      matchesGoldenFile('goldens/search_he.png'),
    );
  }, tags: ['golden']);
}
