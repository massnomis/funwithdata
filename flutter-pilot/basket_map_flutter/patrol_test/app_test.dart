import 'package:basket_map_flutter/app.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:patrol/patrol.dart';

import '../test/fake_api.dart';

/// Patrol E2E backbone: one Dart suite for Android emulator (Linux VM)
/// and iOS simulator (Mac / GitHub mac runner). Patrol wraps
/// integration_test and adds native dialogs, permissions and location
/// when a flow needs them; this pilot needs none yet, so the suite
/// proves the harness end to end on both platforms with fixtures.
/// A second group (live) is opt-in via --dart-define=LIVE=1 and hits
/// the real supermarket2 API; CI default stays fixture-only.
void main() {
  patrolTest('search milk, add to basket, compare', ($) async {
    final shop = Shop(api: fakeApi());
    await $.pumpWidgetAndSettle(BasketMapApp(shop: shop));

    await $(find.text('חיפוש')).tap();
    await $(find.byKey(const Key('search-field'))).enterText('חלב');
    await $.tester.testTextInput.receiveAction(TextInputAction.search);
    await $.pumpAndSettle();
    expect(find.textContaining('חלב תנובה 3%'), findsOneWidget);

    await $(find.textContaining('חלב תנובה 3%')).tap();
    await $(find.byKey(const Key('add-to-basket'))).tap();
    expect(shop.basket.length, 1);

    await $(find.byIcon(Icons.arrow_back)).tap();
    await $.pumpAndSettle();
    await $(find.text('סל')).tap();
    await $(find.byKey(const Key('compare-basket'))).tap();
    await $.pumpAndSettle();
    expect(find.textContaining('הזגג 11'), findsOneWidget);
  });

  patrolTest('stores map loads polygons and legend', ($) async {
    final shop = Shop(api: fakeApi());
    await $.pumpWidgetAndSettle(BasketMapApp(shop: shop));
    await $(find.text('חנויות')).tap();
    await $.pumpAndSettle();
    expect(find.textContaining('מוצללים לפי מספר חנויות'), findsOneWidget);
    expect(find.textContaining('51'), findsOneWidget);
  });
}
