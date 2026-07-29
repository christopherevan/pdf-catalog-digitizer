<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

/**
 * Catalog schema.
 *
 * Two parallel EAV branches, deliberately NOT merged into one table:
 *   - product_features  : product-level specs (Series, Pitch, Unit of measure)
 *                         shared by every part under that product
 *   - part_attributes   : per-SKU attributes (Width, Material, Bore)
 *                         that vary between part numbers
 * They come from two separate systems on the source site and, importantly,
 * their id namespaces OVERLAP (Movex id 52 = "Industry" as a feature but
 * "Temperature range dry" as an attribute group). Keeping them in separate
 * tables is what makes that safe.
 *
 * All lookup tables use OUR surrogate id as the PK and keep the supplier's
 * own id in external_id, so a second supplier can never collide.
 */
return new class extends Migration
{
    public function up(): void
    {
        Schema::create('catalog_categories', function (Blueprint $table) {
            $table->id();
            $table->foreignId('supplier_id')->constrained('suppliers')->cascadeOnDelete();
            $table->foreignId('parent_id')->nullable()
                  ->constrained('catalog_categories')->nullOnDelete();
            $table->string('name');
            $table->string('full_path');   // "Sprockets & Turning disks > Belt sprockets"
            $table->timestamps();
            $table->unique(['supplier_id', 'full_path']);
        });

        // ---- YOUR taxonomy (supplier-independent) ----
        // Deliberately separate from catalog_categories: that one mirrors each
        // supplier's own tree, this one is yours, so Movex's "Modular Belts"
        // and Modutech's can resolve to the SAME type.
        Schema::create('catalog_product_types', function (Blueprint $table) {
            $table->id();
            $table->foreignId('parent_id')->nullable()
                  ->constrained('catalog_product_types')->nullOnDelete();
            $table->string('name');
            $table->string('slug')->unique();     // public URLs
            $table->unsignedInteger('sort_order')->default(0);
            $table->timestamps();
        });

        // Bulk assignment: map a supplier's raw breadcrumb to one of your
        // types, so ~1000 products inherit instead of being tagged one by one.
        // New products from later crawls slot in automatically.
        Schema::create('catalog_category_type_map', function (Blueprint $table) {
            $table->id();
            $table->foreignId('supplier_id')->constrained('suppliers')->cascadeOnDelete();
            $table->string('category_path');      // "Chains > Plastic Chains"
            $table->foreignId('product_type_id')
                  ->constrained('catalog_product_types')->cascadeOnDelete();
            $table->timestamps();
            $table->unique(['supplier_id', 'category_path']);
        });

        Schema::create('catalog_products', function (Blueprint $table) {
            $table->id();
            $table->foreignId('supplier_id')->constrained('suppliers')->cascadeOnDelete();
            $table->foreignId('category_id')->nullable()
                  ->constrained('catalog_categories')->nullOnDelete();
            // Your assignment. The importer NEVER writes this - it's resolved
            // from catalog_category_type_map, or set by hand. `locked` means
            // you set it manually and a re-map must not overwrite it.
            $table->foreignId('product_type_id')->nullable()
                  ->constrained('catalog_product_types')->nullOnDelete();
            $table->boolean('product_type_locked')->default(false);
            $table->unsignedBigInteger('external_id')->nullable(); // supplier's id_product
            $table->string('source_url', 500)->unique();
            $table->string('title');
            $table->string('category_path')->nullable();  // raw breadcrumb as scraped
            $table->text('description')->nullable();
            $table->json('image_urls')->nullable();
            $table->json('assets')->nullable();   // drawing/photo refs, not queryable specs
            // Freshness: stamped every import. A row whose last_seen_at is
            // older than the current run wasn't in the supplier's catalog any
            // more - discontinued, renamed, or moved. Deactivated rather than
            // deleted, so a single bad crawl can't silently wipe the catalog.
            $table->timestamp('last_seen_at')->nullable();
            $table->boolean('is_active')->default(true);
            $table->timestamps();
            $table->index(['supplier_id', 'external_id']);
            $table->index(['is_active', 'product_type_id']);
        });

        // ---- product-level feature system ----
        Schema::create('catalog_features', function (Blueprint $table) {
            $table->id();
            $table->foreignId('supplier_id')->constrained('suppliers')->cascadeOnDelete();
            $table->unsignedInteger('external_id');   // supplier's feature id, e.g. 53
            $table->string('name');                   // "Unit of measure"
            $table->string('display_name')->nullable();      // your label override
            $table->integer('position')->nullable();         // supplier's display order
            $table->timestamps();
            $table->unique(['supplier_id', 'external_id']);
        });

        Schema::create('catalog_product_features', function (Blueprint $table) {
            $table->foreignId('product_id')->constrained('catalog_products')->cascadeOnDelete();
            $table->foreignId('feature_id')->constrained('catalog_features')->cascadeOnDelete();
            $table->string('value');
            $table->primary(['product_id', 'feature_id']);
            $table->index(['feature_id', 'value']);   // "all products where Series = X"
        });

        // ---- per-SKU attribute system ----
        Schema::create('catalog_attribute_groups', function (Blueprint $table) {
            $table->id();
            $table->foreignId('supplier_id')->constrained('suppliers')->cascadeOnDelete();
            $table->unsignedInteger('external_id');   // supplier's id_attribute_group, e.g. 45
            $table->string('name');                   // "Width" - supplier's internal name
            $table->string('public_name')->nullable(); // supplier's own public label
            // Your override, for the cases where BOTH of the above are still
            // internal artifacts ("L radio", "D radio um", "Radius select
            // noum", "Z-", "Sp"). Public pages render:
            //   display_name ?? public_name ?? name
            $table->string('display_name')->nullable();
            $table->string('group_type')->nullable(); // "select", "radio"
            // Supplier's display order for this dropdown/section. Ordering
            // catalog pages by this inherits Movex's domain-sensible sequence
            // (Width, then Radius, then Internal Radius) instead of falling
            // back to arbitrary id order.
            $table->integer('position')->nullable();
            $table->timestamps();
            $table->unique(['supplier_id', 'external_id']);
        });

        Schema::create('catalog_parts', function (Blueprint $table) {
            $table->id();
            $table->foreignId('product_id')->constrained('catalog_products')->cascadeOnDelete();
            $table->unsignedBigInteger('external_id')->nullable(); // combination id

            // Stable identity, independent of part_number. Deterministic from
            // (supplier, product, variant) - e.g. "modutech:mp80c:pp". This is
            // what the importer matches on, so a part_number can later be
            // filled in or corrected WITHOUT creating a duplicate row.
            $table->string('source_key')->unique();

            // Nullable: some suppliers publish no SKU for a variant (Modutech
            // lists MP80C only as PP / Acetal). Nothing FKs to this column, so
            // an empty one is fine until real codes arrive.
            //
            // Note there is deliberately NO variant_label column: what makes a
            // variant distinct is already in catalog_part_attributes (Material
            // = "PP"), exactly as it is for suppliers that do publish SKUs. A
            // display label is derived from the attributes that vary between
            // the parts of a product, not stored a second time.
            $table->string('part_number')->nullable();
            $table->enum('part_number_source', ['supplier', 'synthetic', 'none'])
                  ->default('supplier');

            $table->json('attributes_raw')->nullable();  // safety-net copy as scraped
            $table->timestamp('last_seen_at')->nullable();
            $table->boolean('is_active')->default(true);
            $table->timestamps();
            $table->index('part_number');
            $table->index(['product_id', 'is_active']);
            $table->index(['product_id', 'part_number']);
        });

        // ---- translations ----
        // One polymorphic table instead of products_translations +
        // attribute_groups_translations + ... . Volume is small (1006 products
        // x 2 fields x n locales, plus ~200 label rows), and it means adding a
        // new translatable entity later needs no migration.
        //
        // English is NOT stored here - it lives in the base tables as the
        // fallback. Only non-default locales get rows, so an untranslated
        // product simply has none.
        Schema::create('catalog_translations', function (Blueprint $table) {
            $table->id();
            $table->morphs('translatable');       // catalog_products, catalog_attribute_groups, ...
            $table->string('locale', 5);          // "id", "en-GB"
            $table->string('field', 50);          // "title", "description", "display_name", "name"
            $table->text('value');
            $table->timestamps();
            $table->unique(['translatable_type', 'translatable_id', 'locale', 'field'],
                           'catalog_translations_unique');
        });

        Schema::create('catalog_part_attributes', function (Blueprint $table) {
            $table->foreignId('part_id')->constrained('catalog_parts')->cascadeOnDelete();
            $table->foreignId('attribute_group_id')->constrained('catalog_attribute_groups')->cascadeOnDelete();
            $table->string('value');
            $table->primary(['part_id', 'attribute_group_id']);
            $table->index(['attribute_group_id', 'value']);  // "all parts where Width = X"
        });
    }

    public function down(): void
    {
        Schema::dropIfExists('catalog_translations');
        Schema::dropIfExists('catalog_part_attributes');
        Schema::dropIfExists('catalog_parts');
        Schema::dropIfExists('catalog_attribute_groups');
        Schema::dropIfExists('catalog_product_features');
        Schema::dropIfExists('catalog_features');
        Schema::dropIfExists('catalog_products');
        Schema::dropIfExists('catalog_category_type_map');
        Schema::dropIfExists('catalog_product_types');
        Schema::dropIfExists('catalog_categories');
    }
};
